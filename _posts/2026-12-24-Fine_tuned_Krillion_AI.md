---
layout: post
title: "Fine-tuned an AI on Krillion"
date: 2026-12-24
tags: math LLM LoRA Fine-tune
categories: Fine-Tuning
---

# TLDR

I experimented with fine-tuning Qwen3-1.7B to generate higher-scoring answers for Krillion, a trivia game where rarer answers receive more points. I compared the base model, supervised fine-tuning (SFT), and reinforcement learning with GRPO. Across 16 stochastic evaluation runs, GRPO achieved a modest 0.93% improvement in average score over the base model, while its best individual run improved by 11.53% over the best base-model run.

## Introduction

Krillion.io is a popular trivia game where you are given trivia questions and your goal is to score the most points where more points are given to rarer answers. I saw a post on LinkedIn that brought up the idea of fine-tuning a model to get better at Krillion. People have used intelligent frontier models before and have scored very highly compared to the average human, but can a smaller less intelligent model take us the same distance. This was also my first experience fine-tuning a model and so I thought why not have some fun and try to get better at an online trivia game.

## Experiment

The first part of any machine learning or AI experiment is our data. Thankfully people have been tracking questions and answer banks for problems spanning months. After some web search I was able to find a Github repository([here](https://github.com/Microhx/krillion-answers)) with over 2 millions rows of questions, answers, and their corresponding rarity that's associated with a score

## Model

The model we use is not entirely relevant as long we can reasonably train on it. Having access to Colab pro which gives me access to GPU's such as an L4 and T4. This lets me run some small Qwen3 models and train them in a reasonable amount of time. Specifically, I choose the Qwen3-1.7B model with it's support on HuggingFace.

## LoRA Finetuning

In essence we want to change the models weights so that it gets better at krillion questions. Since we are compute bound we want to do this in an efficient way usually called PEFT(Parameter Efficient Fine-tuning). One of these methods is LoRA(Low Rank Adaptation). This method freezes the models original weight while attaching 2 low rank matrices to modules in the model layers that update that modules weights. Training these smaller matrices siginifcally reduces the number of trainable parameters but more importantly the memory usage

$$
W' = W + BA
$$

### Supervised Fine Tuning

With supervised fine-tuning the main goal is teach the model the structure of what we want our answers to actually look like. For example, when prompting the base model with a question, the model provides a verbose answers detailing why it choose that answer and why it thinks its rare. For Krillion, we only want the answer, we don't need the reasoning with it. This is the first step of our fine-tuning and remember that this is mostly structural, the model has no indication that rarer answers are better but more so learns to tend to the distribution of what it sees. The rarity feedback will be given during the RL loop. Initially I only trained on the answers and tried pushing the model to only stating the answer with a very simple system prompt. This didn't work that well as what started to happen was the model would include think tokens next to answers making exact answer matching tedious. I changed the system prompt to be more descriptive and enforced a pseudo structured output telling the model to put it's answer between answer tokens(Ex: \<answer\> Model's answer \<\answer\>). This was a lot easier to control and with a better system prompt the answers were a lot better in terms of formatting. Actually with the more detailed system prompt, SFT actually seemed unnecessary which prompted me to skip SFT entirely and go straight to reinforcement learning in a different experiment

With LoRA where you attach these matrices matter. This is another area for experimentation. In my experiment I only attached it to the attention matrices as that supposedly changes how the context is formed. Attaching it the MLP blocks can possibly interpreted as changing how the task is represented. Both sound reasonable for this task so it's another area of experimentation

With 2 million examples, even on L4 GPU it would takes hundreds of hours. So I took a subset of this data of the size 120k and trained on that with the loss starting near 1. This already signaled to me that the model doesn't need much help understanding the format. This makes sense as the model was already post-trained to correctly follow instructions. I more so did this section as an better guarantee that the model follows the structure and also just how to learn to fine-tune. Now that the model knows how to answer in a proper way, we can train it to understand that rarer answers are better

### RLVR

This section can be considered reinforcement with verifiable rewards. Verifiable rewards are deterministic functions that calculate reward instead of relying on a model to estimate a reward. With this experiment, we have the given score for a valid question as the reward indication. We can reliably extract the answer from a model output and see if the model answer matches any of the answers from the dataset. If there are no matches we can provide no reward. A limitation with this experiment is that answers that could be valid still could be scored with 0 reward if the database doesn't track it. I used Group Relative Policy Optimization(GRPO) as the RL algorithm meaning the model generate multiple answers for one prompt. Then it would calculate the reward for each answer and then create advantages based on the relative differences between answers and use these advantages to update the policy. I sampled at a temperature of 0.7 and set the number of generations to 8 to allow to the model to see many differences.

## Evaluation

I evaluated on a test dataset going through every unique question, sampling and normalizing the models output and checking if the answer is one of the database answers. If it is, we count the score with the associated answer and track which answer rarity it was.

The test dataset has 108 questions meaning if the model got one in a krillion every time it would score a 10800. At first I tried greedy decoding but it seemed that most likely token didn't change after the fine-tuning phases pushing me to sample at a non zero temperature. I sampled at a temperature of 0.7 which introduces randomness so I performed 16 runs on the same dataset to hopefully get a better estimate on model capability.

## Results

### Trial 1

In terms of training configs. I trained using 10,000 samples for GRPO on a L4 GPU and I did SFT with 120k samples.

#### Average Performance (16 Evaluation Runs)

| Metric              |      Base |       SFT |   SFT + GRPO |
| ------------------- | --------: | --------: | -----------: |
| **Total Score**     |  2,624.67 |  2,617.67 | **2,635.67** |
| Krillions (100 pts) |      0.60 |      0.67 |         0.53 |
| Deep Cuts (85 pts)  |  **9.27** |      7.73 |         8.60 |
| Rares (60 pts)      |     15.20 |     15.80 |    **16.60** |
| Schoolers (30 pts)  |     23.53 | **26.67** |        23.33 |
| Planktons (10 pts)  | **14.80** |     13.27 |        14.33 |
| Miscellaneous       |      0.73 |  **0.87** |         0.80 |
| Unmatched Answers   |     45.87 |     45.00 |        45.80 |

Figure 1: Tracks the average performance over 16 runs of the test dataset.

##### Average Score Improvement

| Comparison    | Score Difference | Relative Improvement |
| ------------- | ---------------: | -------------------: |
| GRPO vs. Base |           +11.00 |               +0.42% |
| GRPO vs. SFT  |           +18.00 |               +0.69% |
| SFT vs. Base  |            -7.00 |               -0.27% |

Figure 2: The average score differences and relative improvements using the formula

$$
\frac{score_2-score_1}{score_1} * 100
$$

#### Maximum Performance (16 Evaluation Runs)

| Metric              |   Base |    SFT | SFT + GRPO |
| ------------------- | -----: | -----: | ---------: |
| **Total Score**     |  2,905 |  2,970 |  **3,240** |
| Krillions (100 pts) |      2 |      2 |          2 |
| Deep Cuts (85 pts)  |     13 |     11 |     **15** |
| Rares (60 pts)      |     19 |     20 |     **22** |
| Schoolers (30 pts)  |     30 | **33** |         29 |
| Planktons (10 pts)  | **18** |     16 |         17 |
| Miscellaneous       |      2 |      2 |          2 |
| Unmatched Answers   |     41 |     39 |         39 |

Figure 3: A table featuring the best performances in each category. It doesn't showcase the run corresponding to the best score but the best performance in each category.

#### Performance Distribution(16 Evaluation Runs)

| Metric                       |   Base |    SFT | SFT + GRPO |
| ---------------------------- | -----: | -----: | ---------: |
| 90th Percentile Score        |  2,892 |  2,829 |  **2,935** |
| Probability of Score > 2,800 | 33.33% | 26.67% |     33.33% |
| Probability of Score > 3,000 |     0% |     0% |  **6.67%** |

Figure 4: Displays how many of the runs were high scoring

#### Key Observations

1. **SFT degraded performance.** Its average score was slightly lower than the original base model. I think this was due to the model implicitly imitating the distribution of answers it saw during training.
2. **GRPO achieved the highest average score.** However, its improvement was modest: 0.42% over the base model and 0.69% over SFT.
3. **GRPO achieved the strongest individual result**, scoring 3,240 points, an 11.53% improvement over the best base-model run.
4. **GRPO had the highest 90th-percentile score**, suggesting stronger upper-end performance, although more evaluation runs are needed to establish consistency.
5. The missed answers stayed consistent across models.

I wasn't entirely satisfied with the modest performance improvement so I decided to run a couple more experiments based on a couple of things. First, since SFT degraded performance I wanted to try and train it with LoRA and GRPO right from the beginning as it seems GRPO recovered an improved some loss. Second, I wanted to try and train the model longer overnight to see if we can see some performance improvements. Finally, when we used SFT we showed a variety of answers focusing on showing unique prompts however I wanted to see if we could see performance gains if only showed it what deep cut, rare, and one in a krillion answers looked like.

## Trial 2: Extended Evaluation

This experiment compares five training configurations across 16 stochastic evaluation runs:

- **Base Model:** Qwen3-1.7B without fine-tuning.
- **Base + GRPO:** GRPO applied directly to the base model.
- **Filtered SFT + GRPO:** SFT on a filtered dataset emphasizing Deep Cuts, Rares, and Krillions, followed by GRPO.
- **Full SFT:** SFT on the full dataset, without GRPO.
- **Full SFT + GRPO:** Full-dataset SFT followed by GRPO.

The GRPO experiments used 10,000 training samples on an NVIDIA L4 GPU. Full SFT used 120,000 samples.

#### Average Performance (16 Evaluation Runs)

| Metric                 | Base Model | Base + GRPO | Filtered SFT + GRPO | Full SFT | Full SFT + GRPO |
| ---------------------- | ---------: | ----------: | ------------------: | -------: | --------------: |
| **Total Score**        |   2,630.62 |    2,615.00 |        **2,655.00** | 2,592.81 |        2,571.56 |
| Krillions (100 pts)    |   **1.00** |        0.69 |                0.94 |     0.56 |            0.88 |
| Deep Cuts (85 pts)     |       8.00 |        8.38 |                7.94 | **8.44** |            8.06 |
| Rares (60 pts)         |      16.12 |       16.25 |           **17.12** |    16.06 |           15.38 |
| Schoolers (30 pts)     |  **24.56** |       23.56 |               23.38 |    23.31 |           24.00 |
| Planktons (10 pts)     |      13.12 |       13.94 |           **14.56** |    14.50 |           14.31 |
| Miscellaneous (>0 pts) |   **1.00** |        0.88 |                0.81 |     0.75 |            0.88 |
| Misses                 |      46.19 |       46.31 |           **45.25** |    46.38 |           46.50 |

Figure 1: Average performance across 16 stochastic evaluation runs.

#### Average Score Improvement

| Comparison                   | Score Difference | Relative Improvement |
| ---------------------------- | ---------------: | -------------------: |
| Base + GRPO vs. Base         |           -15.62 |               -0.59% |
| Filtered SFT + GRPO vs. Base |       **+24.38** |           **+0.93%** |
| Full SFT vs. Base            |           -37.81 |               -1.44% |
| Full SFT + GRPO vs. Base     |           -59.06 |               -2.25% |

Figure 2: Average score differences relative to the base model. Relative improvement is calculated using:

#### Maximum Performance (16 Evaluation Runs)

| Metric                 | Base Model | Base + GRPO | Filtered SFT + GRPO | Full SFT | Full SFT + GRPO |
| ---------------------- | ---------: | ----------: | ------------------: | -------: | --------------: |
| **Total Score**        |      2,870 |       2,995 |           **3,190** |    3,165 |           2,855 |
| Krillions (100 pts)    |          2 |           2 |                   2 |        2 |               2 |
| Deep Cuts (85 pts)     |         11 |          12 |              **13** |       11 |          **13** |
| Rares (60 pts)         |         19 |          21 |              **23** |       22 |              22 |
| Schoolers (30 pts)     |     **32** |          28 |                  28 |       29 |              28 |
| Planktons (10 pts)     |         18 |          16 |                  17 |   **19** |              17 |
| Miscellaneous (>0 pts) |          2 |           2 |                   1 |        1 |               1 |
| Misses                 |         39 |          42 |              **38** |       40 |              42 |

Figure 3: Best performance in each category across the 16 runs. Category maxima may come from different runs and do not necessarily describe the run with the highest total score.

#### Best Total-Score Runs

| Model               | Best Run          | Total Score | Improvement vs. Best Base Run |
| ------------------- | ----------------- | ----------: | ----------------------------: |
| Base Model          | `ext_eval_run_10` |       2,870 |                             — |
| Base + GRPO         | `ext_eval_run_1`  |       2,995 |                        +4.36% |
| Filtered SFT + GRPO | `ext_eval_run_4`  |   **3,190** |                   **+11.15%** |
| Full SFT            | `ext_eval_run_4`  |       3,165 |                       +10.28% |
| Full SFT + GRPO     | `ext_eval_run_5`  |       2,855 |                        -0.52% |

Figure 4: Highest-total-score run for each configuration. Improvements compare each model's best run against the base model's best run of 2,870 points.

#### Performance Distribution (16 Evaluation Runs)

| Metric                       | Base Model | Base + GRPO | Filtered SFT + GRPO |  Full SFT | Full SFT + GRPO |
| ---------------------------- | ---------: | ----------: | ------------------: | --------: | --------------: |
| 90th Percentile Score        |    2,835.0 |     2,850.0 |         **2,945.0** |   2,837.5 |         2,832.5 |
| Probability of Score > 2,800 |     18.75% |      25.00% |          **31.25%** |    12.50% |          18.75% |
| Probability of Score > 3,000 |      0.00% |       0.00% |           **6.25%** | **6.25%** |           0.00% |

Figure 5: Upper-tail performance across the 16 runs. Each run represents 6.25 percentage points.

### Key Observations

1. **Filtered SFT + GRPO achieved the highest average score.** Its average was 2,655, a 0.93% improvement over the base model. It was also the only configuration that improved average performance over the base model.

2. **GRPO applied directly to the base model did not improve average performance.** Its average score was 0.59% below the base model. GRPO alone was not sufficient to produce a reliable average improvement in this experiment.

3. **Full SFT reduced average performance, and adding GRPO did not recover it.** Full SFT averaged 2,592.81, while Full SFT + GRPO averaged 2,571.56. Both were below the base model.

4. **Filtered SFT + GRPO produced the strongest individual result.** Its best run scored 3,190, which was 11.15% higher than the best base-model run. Full SFT also had a strong best run of 3,165 despite having a lower average score. This illustrates why best-run performance should be considered separately from average performance.

5. **Filtered SFT + GRPO had the strongest upper-tail results.** It had the highest 90th-percentile score (2,945) and the highest rate of scores above 2,800 (31.25%).

6. **The category distribution shifted rather than improving uniformly.** Filtered SFT + GRPO produced more Rares and Planktons on average than the base model, while Krillions and Deep Cuts remained approximately level.

7. **Miss counts were broadly similar across configurations.** The average ranged from 45.25 to 46.50. A miss means the generated answer was not matched in the evaluation database; it does not necessarily mean the answer was invalid or hallucinated.

## Interpretation and Next Steps

The strongest result so far is the combination of filtered SFT and GRPO. One possible explanation is that filtered SFT gives the model a more useful starting answer distribution for subsequent reward optimization. However, these results do not yet isolate the contribution of each training stage.

The next experiment should compare **Filtered SFT alone** against **Filtered SFT + GRPO**. This would help determine whether the improvement comes primarily from the filtered supervised data or from the subsequent GRPO stage. In addition since, these runs had the best performance over a couple of runs, I want to try and really train these for longer and see how well they perform.

### Final Trial

After experimenting with different training strategies, I evaluated three configurations over 30 stochastic runs:

- **Base Model:** Original Qwen3-1.7B.
- **Filtered SFT:** Fine-tuned on 250K examples emphasizing rare answers.
- **Filtered SFT + GRPO:** The filtered SFT model further trained with GRPO on 20K samples.

The goal was to investigate whether supervised fine-tuning on rare answers, followed by reinforcement learning, could improve the model's ability to generate higher-scoring trivia answers.

#### Average Performance (30 Evaluation Runs)

| Metric                 | Base Model | Filtered SFT | Filtered SFT + GRPO |
| ---------------------- | ---------: | -----------: | ------------------: |
| **Total Score**        |   2,038.33 |     2,007.00 |        **2,048.67** |
| Krillions (100 pts)    |       0.23 |         0.23 |            **0.27** |
| Deep Cuts (85 pts)     |       5.67 |         5.63 |            **5.67** |
| Rares (60 pts)         |      13.10 |        12.60 |           **13.30** |
| Schoolers (30 pts)     |      21.10 |    **21.13** |               21.00 |
| Planktons (10 pts)     |  **10.13** |         9.93 |                9.93 |
| Miscellaneous (>0 pts) |       0.87 |     **1.03** |                0.87 |
| Misses                 |      58.90 |        59.43 |           **58.97** |

Figure 1: Average performance across 30 stochastic evaluation runs.

#### Average Score Improvement

| Comparison                           | Score Difference | Relative Improvement |
| ------------------------------------ | ---------------: | -------------------: |
| Filtered SFT vs. Base                |           -31.33 |               -1.54% |
| Filtered SFT + GRPO vs. Base         |       **+10.34** |           **+0.51%** |
| Filtered SFT + GRPO vs. Filtered SFT |           +41.67 |               +2.08% |

Figure 2: Average score differences and relative improvements.

#### Maximum Performance (30 Evaluation Runs)

| Metric                 | Base Model | Filtered SFT | Filtered SFT + GRPO |
| ---------------------- | ---------: | -----------: | ------------------: |
| **Total Score**        |  **2,665** |        2,375 |               2,515 |
| Krillions (100 pts)    |          1 |            2 |                   2 |
| Deep Cuts (85 pts)     |         11 |       **12** |                   9 |
| Rares (60 pts)         |         19 |           18 |              **19** |
| Schoolers (30 pts)     |     **27** |       **27** |                  25 |
| Planktons (10 pts)     |     **15** |           13 |                  14 |
| Miscellaneous (>0 pts) |          2 |            2 |                   2 |
| Misses                 |         52 |       **51** |                  52 |

Figure 3: Best performance in each category. Category maxima may come from different runs.

#### Best Individual Runs

| Model               | Best Run          | Total Score |
| ------------------- | ----------------- | ----------: |
| Base Model          | `ext_eval_run_3`  |   **2,665** |
| Filtered SFT        | `ext_eval_run_28` |       2,375 |
| Filtered SFT + GRPO | `ext_eval_run_13` |       2,515 |

Figure 4: Highest total score achieved by each configuration.

#### Performance Distribution (30 Evaluation Runs)

| Metric                       | Base Model | Filtered SFT | Filtered SFT + GRPO |
| ---------------------------- | ---------: | -----------: | ------------------: |
| 90th Percentile Score        |      2,276 |        2,248 |           **2,331** |
| Probability of Score > 2,800 |         0% |           0% |                  0% |
| Probability of Score > 3,000 |         0% |           0% |                  0% |

Figure 5: Comparison of upper-tail performance across 30 runs.

#### Key Observations

1. **Filtered SFT + GRPO achieved the highest average score.** Its average score was 2,048.67, approximately 0.51% higher than the original base model.

2. **Filtered SFT alone did not improve average performance.** Despite training on 250K rare-answer examples, it's average score was lower than the base model.

3. **GRPO recovered the performance lost during SFT.** Adding GRPO increased the average score by 2.08% relative to Filtered SFT, bringing the resulting model slightly above the original base model.

4. **GRPO improved upper-tail performance.** Filtered SFT + GRPO achieved the highest 90th-percentile score of 2,331, compared with 2,276 for the base model.

5. **The best individual result came from the base model.** Its highest score was 2,665, while Filtered SFT + GRPO reached 2,515. This shows that the strongest average and upper-tail performance did not necessarily correspond to the highest single run.

### My Conclusion

The final results showed a modest average improvement of approximately 0.5% over the base model, with an earlier 16-run evaluation showing an improvement of approximately 0.93%. While the gains were not dramatic, GRPO consistently offered an interesting direction for improving upper-tail performance.

The main takeaway is that training a small language model to generate higher-scoring answers is possible, but optimizing for rarity is challenging. Dataset composition, reward design, and training duration all appear to influence the resulting answer distribution. If you have any ideas please feel free to email me but for now I am going to conclude this project.
