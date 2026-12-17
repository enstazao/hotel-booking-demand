from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int  # (dim V) comes from the tokenizer at runtime
    block_size: int  # (dim T) max context_length for prediction
    n_embd: int  # (dim C) size of a token embedding, 512 in reference paper
    n_head: int  # number of independent attention heads
    n_layer: int  # number of stacked transformer blocks
    # dimension of the ffwd layer should be bigger than the embeddings.
    # the attention is all you need paper says by a factor of 4.
    ffwd_expansion: int
    # share weights that are randomly set to zero during training.
    # the attention is all you need paper uses 0.1.
    dropout: float

    # n_head must be a divisor of n_embd (see multi head attention)
    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int  # (dim B) independent sequences to process parallelly in one pass
    max_iters: int  # training iterations
    learning_rate: float
    eval_interval: int  # print the loss every eval_interval iterations
    eval_iters: int


class AttentionHead(nn.Module):
    """One head of masked (causal) self-attention"""

    def __init__(self, config: ModelConfig, head_size: int) -> None:
        super().__init__()
        # input: vectors of size C. output: vectors of size head_size.
        # "Typically, people dont use bias in these linear layers" (?)
        self.key = nn.Linear(
            in_features=config.n_embd, out_features=head_size, bias=False
        )
        self.query = nn.Linear(
            in_features=config.n_embd, out_features=head_size, bias=False
        )
        self.value = nn.Linear(
            in_features=config.n_embd, out_features=head_size, bias=False
        )

        # dont want to have to recreate the lower triangular for masking every use.
        # so it gets stored in a buffer.
        # a buffer is part of the module's state
        # but is not a parameter, so the optimizer doesn't train it
        self.register_buffer(
            name="tril",
            tensor=torch.tril(input=torch.ones(config.block_size, config.block_size)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k = self.key(x)  # (B, T, hs)
        q = self.query(x)  # (B, T, hs)
        v = self.value(x)  # (B, T, hs)

        # attention scores (affinities), scaled by 1/sqrt(hs)
        # x^{-0.5} = 1/sqrt(x)
        # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        scores = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5

        # hide (mask) the future.
        # tril is built once as TxT
        # but T can be shorter than block_size during generation.
        # so it has to be sliced up to T
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # attention weights
        weights = F.softmax(input=scores, dim=-1)  # (B, T, T)

        # each output row is a weighted average of the value vectors
        out = weights @ v  # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        # create a list of num_heads independent attention heads
        # the C of the attention heads have to add up to n_embd
        # because they get concatenated
        self.heads = nn.ModuleList(
            modules=[
                AttentionHead(config=config, head_size=config.n_embd // config.n_head)
                for _ in range(config.n_head)
            ]
        )

        # for mix attention slices
        # without it, each head could only write to its own feature slice of C
        self.mix_heads = nn.Linear(
            in_features=config.n_embd, out_features=config.n_embd
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # each head returns a vector of size  (B, T, hs)
        # concatenated along channels -> (B, T, num_heads * hs)
        # basically, the hs is smaller than n_embd
        # by concatening along C, the length increases to n_embd again
        x = torch.cat(tensors=[h(x) for h in self.heads], dim=-1)

        return self.mix_heads(x)  # (B,T,C)


class FeedFoward(nn.Module):
    """Linear, ReLU, Linear. Also called MLP.

    The idea: tokens have had enough time to communicate with each other (attention).
    But they havent had time to "think on" what they found from the other tokens.

    Attention is communcation. It moves information between positions.
    The feed-forward network is computation. It turns the collected information into new features.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(
                in_features=config.n_embd,
                out_features=config.ffwd_expansion * config.n_embd,
            ),
            nn.ReLU(),
            # ending on ReLU would only let it add to x, never subtract
            # so add another linear layer that turns
            # the output into an update that gets added to x.
            # similar to the mixing of attention heads with a final linear layer.
            nn.Linear(
                in_features=config.ffwd_expansion * config.n_embd,
                out_features=config.n_embd,
            ),
        )

    def forward(self, x):
        return self.net(x)


class GPTBlock(nn.Module):
    """One computation unit of a transformer.
    The transformer stacks communication (attention) layers
    with consequent computation (feedforward) layers.
    Together they form one block. These blocks are repeated
    many times to become a deep neural network.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        # attention heads that run in parallel
        # = communication
        self.sa_heads = MultiHeadAttention(config=config)  # (B,T,C)

        # feed forward network
        # = computation
        self.ffwd = FeedFoward(config)  # (B,T,C)

        # Resacels each embedding vector to have mean 0 and sd 1
        self.lnorm1 = nn.LayerNorm(normalized_shape=config.n_embd)
        self.lnorm2 = nn.LayerNorm(normalized_shape=config.n_embd)

        # dropout randomly zeroes out weights during training
        self.dropout = nn.Dropout(p=config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # enrich embeddings with multi-head self-attention
        # adding to x is the residual connection
        # lnorm on embeddings to keep them from growing extreme values
        # dropout for regularziation
        x = self.lnorm1(x + self.dropout(self.sa_heads(x)))  # (B,T,C)

        # enrich embeddings with feed forward network
        # all tokens go through it independently
        # they all try to enrich the attention data they gathered
        # about each other on their own
        # adding to x is the residual connection
        # lnorm on embeddings to keep them from growing extreme values
        # dropout for regularziation
        x = self.lnorm2(x + self.dropout(self.ffwd(x)))  # (B,T,C)
        return x


class GPT(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.token_embedding_table: torch.nn.Embedding = nn.Embedding(
            num_embeddings=config.vocab_size, embedding_dim=config.n_embd
        )  # (V, C)
        # print("Embedding table:")
        # print(f"  {self.token_embedding_table}")
        # print(f"  {self.token_embedding_table.weight.detach()}")
        self.position_embedding_table = nn.Embedding(
            num_embeddings=config.block_size, embedding_dim=config.n_embd
        )  # (T,C)

        # aiayn also applies dropout to embeddings and pos encodings
        # zeroes out features of the embedding vectors
        self.embd_dropout = nn.Dropout(p=config.dropout)

        # the attention is all you need paper uses 6 blocks
        # each block maps (B,T,C) -> (B,T,C), so they can be chained
        self.blocks = nn.Sequential(
            *[GPTBlock(config=config) for _ in range(config.n_layer)]
        )  # n_layer x (B,T,C)

        self.lm_head = nn.Linear(
            in_features=config.n_embd, out_features=config.vocab_size
        )  # weight (V, C), maps C to V

        # store config in the model as well
        # proven to be helpful
        self.config = config

    def forward(
        self, xb: torch.Tensor, yb: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = xb.shape

        # integer array indexing to get embeddings
        tok_embd = self.token_embedding_table(xb)  # (B,T,C)

        # get position encodings
        pos_embd = self.position_embedding_table(
            torch.arange(end=T, device=xb.device)
        )  # T, C

        # enrich embeddings with positional encoding
        # now x holds not just the token identities (the token embeddings)
        # but also the positions at which they occur
        x = tok_embd + pos_embd  # (B,T,C) + (T,C) = (B,T,C)

        # aiayn also applies dropout to embeddings and pos encodings
        # zeroes out features of the embedding vectors
        x = self.embd_dropout(x)  # (B,T,C)

        # pass embeddings through the stack of sequentials blocks
        x = self.blocks(x)  # (B,T,C)

        # use linear layer to project embeddings to vocabulary space
        logits = self.lm_head(x)  # (B,T,V)

        # print(f"Logits: {logits}")
        if yb is None:
            loss = None
        else:
            # compute negative log likelihood loss
            # goal: return logits and loss
            # isuse: pytorch expects dimensions differently
            B, T, V = logits.shape
            # so we need to juggle them around
            # flatten logits and targets
            logits = logits.view(B * T, V)
            yb = yb.view(B * T)
            # result: blocks and batches concatenated into one
            # one batch has BxT training examples
            # cross entropy returns one loss for the entire batch (mean loss)
            loss = F.cross_entropy(input=logits, target=yb)
        return logits, loss

    def print_embeddings(self) -> None:
        for i, row in enumerate(iterable=self.token_embedding_table.weight.detach()):
            print(f"{i}: {row}")



def train(
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    block_size: int,
) -> None:
    for i in range(config.max_iters):
        # evaluate loss every couple of epochs
        # also evaluate after the last iteration to get the final loss
        if i % config.eval_interval == 0 or i == config.max_iters - 1:
            losses = estimate_loss(
                splits={"train": train_data, "val": val_data},
                model=model,
                config=config,
                block_size=block_size,
            )
            print(
                f"Step {i:>5}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}"
            )

        xb, yb = get_batch(
            data=train_data, block_size=block_size, batch_size=config.batch_size
        )
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)  # reset gradients
        loss.backward()  # compute gradients
        optimizer.step()  # adjust weights using gradients


@torch.no_grad()  # no backprop needed
def estimate_loss(
    splits: dict[str, torch.Tensor],
    model: nn.Module,
    config: TrainConfig,
    block_size: int,
) -> dict[str, float]:
    """Estimate loss by averaging over a number of batches from train and val splits.

    Draw eval_iters many batches for test and val split.
    For each batch, calculate the loss by running the model on the batch.
    At the end, average the loss of all eval_iters batches by split.
    Gives a less noisy estimate of the loss.
    """
    # some pytorch features (e.g. dropoff) behave differently in eval / train
    # so we have to turn it on / off explicitly
    model.eval()

    # dict of train / val losses
    losses: dict[str, float] = {}

    # for train and val split, draw some batches
    # run the model on it and average their loss by split
    for name, data in splits.items():
        batch_losses = torch.zeros(config.eval_iters)
        for i in range(config.eval_iters):
            xb, yb = get_batch(
                data=data, block_size=block_size, batch_size=config.batch_size
            )
            _, loss = model(xb, yb)
            batch_losses[i] = loss.item()
        losses[name] = batch_losses.mean().item()

    model.train()
    return losses


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(low=0, high=len(data) - block_size, size=(batch_size,))
    # print(f"Starting indeces for current batch: {ix}")
    x = torch.stack(tensors=[data[i : i + block_size] for i in ix])
    y = torch.stack(tensors=[data[i + 1 : i + block_size + 1] for i in ix])
    return x, y
