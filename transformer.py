import copy
from collections.abc import Hashable
from dataclasses import dataclass

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

CATEGORICAL_COLUMNS = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "is_repeated_guest",
    "reserved_room_type",
    "deposit_type",
    "agent",
    "has_company",
    "customer_type",
]

NUMERICAL_COLUMNS = [
    "lead_time",
    "arrival_date_year",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "days_in_waiting_list",
    "adr",
    "total_of_special_requests",
]

# special symbols
CLS = "<cls>"  # summary token, belongs to no column
MISSING = "<missing>"  # the cell is empty
OTHER = "<other>"  # the value is rare or not in the training data


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int  # (dim V) comes from the tokenizer at runtime
    n_categorical: int  # number of categorical features
    n_numerical: int  # (dim F) number of numerical features
    n_classes: int  # number of target classes to predict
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
    batch_size: int  # (dim B) bookings to process in parallel in one pass
    max_epochs: int  # one epoch is one pass over all training bookings
    patience: int  # stop after this many epochs without a better val loss


@dataclass(frozen=True)
class EpochResult:
    epoch: int
    train_loss: float
    val_loss: float


@dataclass(frozen=True)
class EncodedBookings:
    """The bookings as tensors, ready for the model."""

    token_ids: torch.Tensor  # (N,T) CLS and the categorical features
    numbers: torch.Tensor  # (N,F) scaled numerical features
    labels: torch.Tensor  # (N) class indices

    def __len__(self) -> int:
        return len(self.labels)

    def select(self, rows: torch.Tensor) -> "EncodedBookings":
        return EncodedBookings(
            self.token_ids[rows], self.numbers[rows], self.labels[rows]
        )

    def split(self, batch_size: int) -> list["EncodedBookings"]:
        rows = torch.arange(len(self), device=self.labels.device)
        return [self.select(batch) for batch in rows.split(batch_size)]


class NumericalScaler:
    """Scales the numerical columns of a table to mean 0 and standard deviation 1."""

    def __init__(self, train_df: pd.DataFrame, columns: list[str]) -> None:
        """Pass only training data, so nothing leaks from val or test."""
        self.columns = columns
        self.mean = train_df[columns].mean()
        self.std = train_df[columns].std()

    def encode(self, df: pd.DataFrame) -> torch.Tensor:
        scaled = (df[self.columns] - self.mean) / self.std
        return torch.tensor(scaled.to_numpy(), dtype=torch.float32)  # (N,F)


class TableTokenizer:
    """Turns the categorical columns of a table into token ids.

    Each (column, value) pair gets its own id. The value alone is not enough,
    because columns can share values: "Direct" is both a market_segment
    and a distribution_channel.
    All pairs share one vocabulary, so one embedding table is enough.
    """

    def __init__(
        self, train_df: pd.DataFrame, columns: list[str], min_count: int
    ) -> None:
        """Build the vocabulary. Pass only training data, so nothing leaks from val or test.

        Values with fewer than min_count training rows become OTHER. A token OTHER is needed
        in case there are values unseen during traning in the validation set.
        But the OTHER token needs training samples, or it will be random values.
        Using the infrequent tokens as training samples for OTHER is the best way to make it
        work.
        """
        self.columns = columns

        # the position in this list is the token id
        self.vocab: list[tuple[str, Hashable]] = [(CLS, CLS)]

        # go through the columns one by one and number every pair.
        for column in columns:
            counts = train_df[column].value_counts()  # ignores empty cells
            frequent_values = sorted(counts[counts >= min_count].index)
            self.vocab += [
                (column, value) for value in [MISSING, OTHER, *frequent_values]
            ]

        self.token_to_id = {token: i for i, token in enumerate(self.vocab)}

    def encode(self, df: pd.DataFrame) -> torch.Tensor:
        """Return the token ids. Each row holds CLS, then one token per feature."""
        ids = {CLS: pd.Series(self.token_to_id[(CLS, CLS)], index=df.index)}
        for column in self.columns:
            value_to_id = {
                value: i
                for (col, value), i in self.token_to_id.items()
                if col == column
            }
            column_ids = df[column].map(value_to_id)
            column_ids = column_ids.fillna(value_to_id[OTHER])
            ids[column] = column_ids.mask(df[column].isna(), value_to_id[MISSING])

        return torch.tensor(pd.DataFrame(ids).to_numpy(), dtype=torch.long)  # (N,T), T = 1 + number of columns

    def decode(self, ids: list[int]) -> list[tuple[str, Hashable]]:
        return [self.vocab[i] for i in ids]


class NumericalEmbedding(nn.Module):
    """Turns each number into a token.

    Every numerical feature has its own small linear layer with 1 input and C outputs.
    The bias tells the features apart when their scaled value is 0.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        # one row per feature. Same initial distribution as nn.Embedding
        self.weight = nn.Parameter(torch.randn(config.n_numerical, config.n_embd))
        self.bias = nn.Parameter(torch.randn(config.n_numerical, config.n_embd))

    def forward(self, numbers: torch.Tensor) -> torch.Tensor:
        # (B,F,1) * (F,C) + (F,C) -> (B,F,C)
        return numbers.unsqueeze(-1) * self.weight + self.bias


def encode_bookings(
    X: pd.DataFrame,
    y: pd.Series,
    tokenizer: TableTokenizer,
    scaler: NumericalScaler,
    device: str,
) -> EncodedBookings:
    return EncodedBookings(
        token_ids=tokenizer.encode(X).to(device),
        numbers=scaler.encode(X).to(device),
        labels=torch.tensor(y.to_numpy(), device=device),
    )


class AttentionHead(nn.Module):
    """One head of self-attention. Every token attends to every other token."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.key(x)  # (B, T, hs)
        q = self.query(x)  # (B, T, hs)
        v = self.value(x)  # (B, T, hs)

        # attention scores (affinities), scaled by 1/sqrt(hs)
        # x^{-0.5} = 1/sqrt(x)
        # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        scores = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5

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
        # one bias vector per categorical feature, shared by all its values
        self.categorical_bias = nn.Parameter(
            torch.randn(config.n_categorical, config.n_embd)
        )
        self.numerical_embedding = NumericalEmbedding(config=config)
        # print("Embedding table:")
        # print(f"  {self.token_embedding_table}")
        # print(f"  {self.token_embedding_table.weight.detach()}")

        # aiayn also applies dropout to the embeddings
        # zeroes out features of the embedding vectors
        self.embd_dropout = nn.Dropout(p=config.dropout)

        # the attention is all you need paper uses 6 blocks
        # each block maps (B,T,C) -> (B,T,C), so they can be chained
        self.blocks = nn.Sequential(
            *[GPTBlock(config=config) for _ in range(config.n_layer)]
        )  # n_layer x (B,T,C)

        # turns the CLS vector into one score per class
        self.classification_head = nn.Linear(
            in_features=config.n_embd, out_features=config.n_classes
        )

        # store config in the model as well
        # proven to be helpful
        self.config = config

    def forward(
        self,
        token_ids: torch.Tensor,  # (B,T)
        numbers: torch.Tensor,  # (B,F)
        yb: torch.Tensor | None = None,  # (B)
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # integer array indexing to get embeddings
        categorical_tokens = self.token_embedding_table(token_ids)  # (B,T,C)
        # CLS is the first token and has no bias, so put a row of zeros on top
        bias = F.pad(self.categorical_bias, pad=(0, 0, 1, 0))  # (T,C)
        categorical_tokens = categorical_tokens + bias  # (B,T,C)
        numerical_tokens = self.numerical_embedding(numbers)  # (B,F,C)

        # append the numerical tokens to the sequence.
        # below, T counts all tokens, categorical and numerical
        x = torch.cat(tensors=[categorical_tokens, numerical_tokens], dim=1)  # (B,T,C)

        # aiayn also applies dropout to the embeddings
        # zeroes out features of the embedding vectors
        x = self.embd_dropout(x)  # (B,T,C)

        # pass embeddings through the stack of sequentials blocks
        x = self.blocks(x)  # (B,T,C)

        # CLS is the first token of every row.
        # it carries no booking data itself, but through attention
        # it has collected information from all feature tokens
        cls_vector = x[:, 0, :]  # (B,C)

        # one score per class for each booking
        logits = self.classification_head(cls_vector)  # (B,n_classes)

        if yb is None:
            loss = None
        else:
            # negative log likelihood, averaged over the bookings in the batch
            # yb holds the class index of each booking, shape (B)
            loss = F.cross_entropy(input=logits, target=yb)
        return logits, loss

    def print_embeddings(self) -> None:
        for i, row in enumerate(iterable=self.token_embedding_table.weight.detach()):
            print(f"{i}: {row}")


def train(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_data: EncodedBookings,
    val_data: EncodedBookings,
    config: TrainConfig,
    verbose: bool = True,
) -> list[EpochResult]:
    """Train with early stopping and return the losses of every epoch.

    Afterwards the model holds the weights of the epoch with the lowest val loss.
    """
    history: list[EpochResult] = []
    best_epoch = 0
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(1, config.max_epochs + 1):
        model.train()  # turns dropout on

        # visit every booking once per epoch, in a new random order
        order = torch.randperm(len(train_data), device=train_data.labels.device)
        for rows in order.split(config.batch_size):
            batch = train_data.select(rows)
            _, loss = model(batch.token_ids, batch.numbers, batch.labels)
            optimizer.zero_grad(set_to_none=True)  # reset gradients
            loss.backward()  # compute gradients
            optimizer.step()  # adjust weights using gradients

        result = EpochResult(
            epoch=epoch,
            train_loss=compute_loss(model, train_data, config.batch_size),
            val_loss=compute_loss(model, val_data, config.batch_size),
        )
        history.append(result)
        if verbose:
            print(
                f"Epoch {epoch:>3}: train loss {result.train_loss:.4f}, "
                f"val loss {result.val_loss:.4f}"
            )

        if result.val_loss < best_val_loss:
            best_epoch = epoch
            best_val_loss = result.val_loss
            # copy, because the optimizer changes the weights in place
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_weights)
    if verbose:
        print(f"Best epoch: {best_epoch} with val loss {best_val_loss:.4f}")
    return history


@torch.no_grad()  # no backprop needed
def compute_loss(model: nn.Module, data: EncodedBookings, batch_size: int) -> float:
    """Mean loss over all bookings in data."""
    model.eval()  # turns dropout off

    total_loss = 0.0
    for batch in data.split(batch_size):
        _, loss = model(batch.token_ids, batch.numbers, batch.labels)
        # the loss is a batch mean and the last batch can be smaller,
        # so weight it by the number of bookings
        total_loss += loss.item() * len(batch)
    return total_loss / len(data)


@torch.no_grad()  # no backprop needed
def predict(model: nn.Module, data: EncodedBookings) -> list[int]:
    """Return the class index with the highest score for each booking."""
    model.eval()  # turns dropout off
    logits, _ = model(data.token_ids, data.numbers)  # (N,n_classes)
    return logits.argmax(dim=1).tolist()
