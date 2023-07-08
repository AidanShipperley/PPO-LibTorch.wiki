# Configuration

Before you get started with training a model, you're going to want to properly configure everything to run as you would like.

To make a configuration file, just create a text document named `PPOConfig.txt` in the same directory that the binary is generated.

Here's an example config I used for CartPole:
```
obs_size = 4
action_size = 1
num_envs = 8
gae_lambda = 0.8
gamma = 0.98
num_steps = 32
ent_coef = 0.0
num_minibatches = 1
learning_rate = 0.001
total_timesteps = 170000
use_cuda = false
checkpoint_updates = 50
```

# PPO Hyperparameters
## Names and Descriptions

| Hyperparameter | Description | Default Value |
| :-----------: | :----------- | :-----------: |
| learning_rate | This determines the step size at which the algorithm updates the parameters of the actor and critic networks. | 0.0003 |
| num_steps | This determines the length of the sequence of actions and observations collected with each policy rollout. | 2048 |
| num_minibatches | This determines the number of samples used in each learning update. | 64 |
| num_envs | This is the number of games you want to take place at the same time in the stacked custom map. PPO uses vectorized environments, which is explained well by [Stable Baselines](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html#vectorized-environments): ***"Vectorized Environments are a method for stacking multiple independent environments into a single environment. Instead of training an RL agent on 1 environment per step, it allows us to train it on n environments per step."*** | 1 |
| anneal_lr | A technique that involves gradually decreasing the learning rate over the course of training a model. | false |
| gamma | The gamma hyperparameter (γ) is the discount factor that determines the weight of future rewards in the advantage function estimated with GAE. | 0.99 |
| gae_lambda | The lambda hyperparameter (λ) determines the degree to which the advantage function estimated with GAE relies on its current value estimate when calculating an updated value estimate. | 0.95 |
| update_epochs | This is the number of times that the algorithm goes through the entire dataset during gradient descent | 10 |
| norm_adv | This will normalize the advantage estimates calculated from the GAE for each mini-batch using Z-Score normalization. | true |
| clip_coef | This determines the extent to which the optimization step can adjust the policy for each mini-batch update. | 0.2 |

## Insight When Adjusting

| Hyperparameter | Result of Increasing | Result of Decreasing |
| :-----------: | :----------- | :----------- |
| learning_rate | Increasing the learning rate can lead to **faster learning**, as the algorithm is making larger updates to the policy network's parameters at each step.<br /><br /> <ul><li>***Benefits:*** This helps if the learning process is slow or if the task being learned is relatively simple.</li><li>***Drawbacks:*** Increasing too much can cause the model to overfit to the training data and may result in poor generalization to new situations.</li></ul> | Decreasing the learning rate can lead to **slower learning**, as the algorithm is making smaller updates to the policy network's parameters at each step. <br /><br /> <ul><li>***Benefits:*** This helps if the task being learned is complex or if the model is overfitting to the training data. </li><li>***Drawbacks:*** Decreasing too much can cause the learning process to become too slow and may result in the model not learning effectively.</li></ul> |
| num_steps | Increasing the number of steps per rollout can lead to more **stable learning**, as the algorithm is using a longer sequence of actions and observations to update the policy network. <br /><br /> <ul><li>***Benefits:*** This helps if the task being learned is complex or if the model is experiencing high variance in its performance. </li><li>***Drawbacks:*** Increasing this can also increase the computational cost of training, as more data must be processed at each learning update.</li></ul> | Decreasing the number of steps per rollout can lead to **faster learning**, as the algorithm is using a shorter sequence of actions and observations to update the policy network. <br /><br /> <ul><li>***Benefits:*** This helps if the learning process is slow or if the task being learned is relatively simple. </li><li>***Drawbacks:*** Decreasing this too much can result in the model experiencing high variance in its performance and may make the learning process unstable.</li></ul> |
| num_minibatches | Increasing the number of mini-batches can lead to **faster learning**, as it increases the available computational parallelism, especially when using CUDA/GPU. <br /><br /> <ul><li>***Benefits:*** This helps if the computation required for a lower mini-batch size is taking too long for your liking. </li><li>***Drawbacks:*** Increasing this progressively reduces the range of learning rates that provide stable convergence and acceptable test performance. </li></ul> Source: [(arXiv:1804.07612)](https://arxiv.org/abs/1804.07612) | Decreasing the number of mini-batches can lead to more **stable learning**. <br /><br /> <ul><li>***Benefits:*** A smaller mini-batch size has been shown to provide improved generalization performance and allows a significantly smaller memory footprint, and provides more up-to-date gradient calculations, which yields more stable and reliable training. </li><li>***Drawbacks:*** Decreasing this is extremely inefficient for current GPUs, resulting in significantly longer training times. </li></ul> Source: [(arXiv:1804.07612)](https://arxiv.org/abs/1804.07612) |
| num_envs | Increasing the number of vectorized environments can improve the efficiency of training, as it allows the model to process even more observations in parallel. <br /><br /> <ul><li>***Benefits:*** This can lead to faster convergence and potentially better performance of the trained model. </li><li>***Drawbacks:*** It can also increase the memory and computational requirements of training, which will limit how much you can speed up your game. You'll need to test this to get the fastest training on your system. </li></ul> | Decreasing the number of vectorized environments reduces the number of observations that the model can process in parallel, which can slow down the training. <br /><br /> <ul><li>***Benefits:*** This helps if the learning process is slow or if the task being learned is relatively simple. </li><li>***Drawbacks:*** Less environments will likely slow down training. </li></ul> |
| gamma | Increasing the gamma will give more weight to future rewards. <br /><br /> <ul><li>***Benefits:*** This can help the agent learn longer-term dependencies and improve its ability to plan for the future. </li><li>***Drawbacks:*** This can also make the agent more sensitive to delays in rewards and potentially lead to unstable learning. </li></ul> | Decreasing the gamma will give more weight to immediate rewards. |
| gae_lambda | Increasing the lambda will correspond to relying more on the actual rewards received in the environment, which can have a high variance. | Decreasing the lambda will correspond to relying more on the current value estimate, which can have a high bias. |
| update_epochs | Increasing the number of update epochs gives more opportunities to learn the relationships in each rollout buffer but could lead to unstable updates if increased too high due to the model repeatedly optimizing itself too much on each rollout buffer | Decreasing the number of update epochs will ensure more stable updates since each specific rollout buffer is used less for gradient descent, but this also results in much slower learning. |
| norm_adv | Depends on Env: <img src="Wiki_Data/per_minibatch_advantage_normalization.JPG" width="300"> Source: [(arXiv:2006.05990)](https://arxiv.org/abs/2006.05990) |  |
| clip_coef | Increasing the clip coefficient allows the optimization to make larger adjustments to the policy, which can lead to faster learning. However, this can also make the optimization more sensitive to noise in the data, which can result in instability and poor performance. | Decreasing the clip coefficient allows the optimization to make smaller adjustments to the policy, which can make the learning process more stable and improve the robustness of the model. However, this can also slow down learning and result in suboptimal performance. |