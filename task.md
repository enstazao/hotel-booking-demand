# Assignment (Group Project), ML 2, Winter Term 26/27

You will analyse a data set using at least two different machine learning methods. You will describe the data, compare the performance of these two methods on your data, interpret the results and write up the results in a report as a well structured Jupyter Notebook. The project has to be presented in a 20 minute presentation.

The assessment of the project work is based on the report, the presentation and the discussion of the report with the lecturer.

## Overview

- The project is not compulsory, but it is worth 20 percent of the course.
- Groups of 3 to 4 students.
- Analyse a medium sized data set using supervised learning.
- Deadline: Saturday, 9 January 2027, 11:55 pm, via Moodle.

## Training, Optimization Strategies and HPO

- Provide at least 2 prediction methods. One of them must be an ANN.
- Compare compute time for training and for inference.
- Always use cross validation.
- Use a hold-out test set (train / validation / test split).
- Use different seeds (if appropriate).
- Report evaluation results with error bars.
- Compare different optimization methods and weight initialization methods for NNs.
- Overfitting.
- Calibration (?).

## Generalization and Regularization

Discuss:

- Inductive bias and model selection.
- Regularization (explicit and implicit).

## Project Structure and Grading

The final notebook must have the following structure:

| Section | Points |
| --- | --- |
| Introduction and a short descriptive analysis of your data | 4 |
| Brief mathematical overview of the two ML methods used | 4 |
| Training and optimization | 5 |
| Evaluation and generalization | 5 |
| Bibliography | 2 |

### Training and Optimization (5 P)

A description of the fitting process for each method, including:

- a summary of how you arrived at your final model
- the choice of hyperparameters and how you made this choice
- an appropriate assessment of the predicted values

### Evaluation and Generalization (5 P)

- A fair comparison of the two methods using the test data.
- A discussion of how you included inductive bias (regularization, learning schedule etc.).

### Bibliography (2 P)

A bibliography of the sources used, referenced in the main text.

Use graphical representations whenever possible.

## Email

Update email from the professor with further advice.

I have a few general comments as you work on your projects:

- Focus on investigating and discussing your training and optimization strategies. How well do your models generalize in your chosen application? In particular, discuss how implicit and explicit regularization affect generalization.
- Give your report or notebook a clear structure. Five or six main sections should be enough, for example Introduction, Data, Methods and Models, Results, Discussion, and Conclusion.
- Long code blocks can make a notebook difficult to follow. Move helper functions and other implementation details into a separate Python module so readers can follow the main steps of your experiments.
- Include a short abstract (three or four sentences) and a table of contents at the beginning.
- Cite the literature and other sources you use, and acknowledge any tools or other assistance you relied on.
- Keep it concise. LLMs can be rather wordy, and I’ll be reading all your reports! ;-)

## Feedback

Feedback from the professor so far.

Try to explicitly distinguish between optimization methods and regularization. 

Some remarks:

- I do not understand the classification task: why should it be interesting to predict check.out, canceled, no.show from data. Can you explain the motivation for this?
- you could/should distingush between intrinsic (Implicit) and extrensic (explicit) regularization. For implicit case, also early stopping seams to always be a good idea, for extrensic it would be worthwile to consider also loss functio regularization (for the MLP).
