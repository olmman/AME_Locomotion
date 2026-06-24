# AME 奖励项设置说明

本文档按照功能分类说明 AME locomotion 任务中的奖励项设置、作用和调参含义。对应代码主要位于：

- `source/ame_locomotion/ame_locomotion/tasks/manager_based/ame_locomotion/29dof/velocity_env_cfg_29dof.py`
- `source/ame_locomotion/ame_locomotion/tasks/manager_based/ame_locomotion/mdp/rewards.py`

`AME-G1-29DOF-v0` 是一个 **粗糙地形速度跟踪 locomotion 任务**。机器人接收 `base_velocity` 命令，在生成的 rough terrain 上学习稳定行走，同时跟踪前向速度和 yaw 角速度。

## 配置说明

奖励项先在 `RewardsCfg` 中定义，然后在 `G1RoughEnvCfg.__post_init__()` 中根据 `FINETUNE` 状态重写权重。

当前文件默认是：

```python
FINETUNE = False
```

因此，实际生效的是 `G1RoughEnvCfg.__post_init__()` 中 `else` 分支里的权重。

动作空间是 29 维关节位置控制：

```python
joint_pos = mdp.JointPositionActionCfg(
    asset_name="robot",
    joint_names=[".*"],
    scale=0.25,
    use_default_offset=True,
)
```

默认训练时的速度命令范围是：

```python
lin_vel_x = (0.0, 1.5)
lin_vel_y = (-0.0, 0.0)
ang_vel_z = (-1.0, 1.0)
```

因此主任务可以概括为：

```text
在 rough terrain 上进行前向速度跟踪和 yaw 角速度跟踪。
```

## 当前实际奖励权重

| 奖励项 | 函数 | 当前权重 |
| --- | --- | ---: |
| `termination_penalty` | `mdp.is_terminated` | `-200` |
| `track_lin_vel_xy_exp` | `mdp.track_lin_vel_xy_yaw_frame_exp` | `2.0` |
| `track_ang_vel_z_exp` | `mdp.track_ang_vel_z_world_exp` | `3.0` |
| `ang_vel_xy_l2` | `mdp.ang_vel_xy_l2` | `-0.05` |
| `undesired_contacts` | `mdp.undesired_contacts` | `-1.0` |
| `dof_torques_l2` | `mdp.joint_torques_l2` | `-1.5e-7` |
| `dof_acc_l2` | `mdp.joint_acc_l2` | `-1.25e-7` |
| `dof_vel_l2` | `mdp.joint_vel_l2` | `-0.001` |
| `dof_pos_limits` | `mdp.joint_pos_limits` | `-1.0` |
| `dof_torques_limits` | `mdp.applied_torque_limits` | `-0.01` |
| `action_rate_l2` | `mdp.action_rate_l2` | `-0.01` |
| `flat_orientation_l2` | `mdp.flat_orientation_l2` | `-2.0` |
| `feet_air_time` | `mdp.feet_air_time_positive_biped` | `0.25` |
| `feet_air_time_variance` | `mdp.air_time_variance_penalty` | `-0.7` |
| `feet_slide` | `mdp.feet_slide` | `-0.1` |
| `feet_stumble` | `mdp.feet_stumble` | `-2.0` |
| `feet_too_near` | `mdp.feet_too_near` | `-1.0` |
| `joint_coordination` | `mdp.joint_coordination_rel` | `-0.2` |
| `joint_deviation_hip` | `mdp.joint_deviation_l1` | `-0.1` |
| `joint_deviation_arms` | `mdp.joint_deviation_l1` | `-0.3` |
| `joint_deviation_waists` | `mdp.joint_deviation_l1` | `-1.0` |

## 1. 任务跟踪类奖励

这类奖励定义 AME 的主任务目标：按照命令速度稳定行走。

### `track_lin_vel_xy_exp`

```python
track_lin_vel_xy_exp = RewTerm(
    func=mdp.track_lin_vel_xy_yaw_frame_exp,
    weight=2.0,
    params={"command_name": "base_velocity", "std": 0.25},
)
```

作用：奖励机器人在 yaw 对齐坐标系下跟踪目标平面线速度。

可以理解为：

```text
error = commanded_xy_velocity - actual_xy_velocity_in_yaw_frame
reward = exp(-error^2 / std^2)
```

由于默认 `lin_vel_y = 0.0`，它主要鼓励机器人按照目标前向速度行走，并减少不必要的侧向漂移。

调参影响：增大权重会更强调速度跟踪；减小权重会让策略更保守，或更多关注稳定性和步态风格。减小 `std` 会让速度误差惩罚更严格，增大 `std` 会提高误差容忍度。

### `track_ang_vel_z_exp`

```python
track_ang_vel_z_exp = RewTerm(
    func=mdp.track_ang_vel_z_world_exp,
    weight=3.0,
    params={"command_name": "base_velocity", "std": 0.25},
)
```

作用：奖励机器人跟踪 yaw 角速度命令。

可以理解为：

```text
error = commanded_yaw_rate - actual_world_yaw_rate
reward = exp(-error^2 / std^2)
```

当前权重为 `3.0`，比线速度跟踪项更高，说明 AME 对 yaw 角速度跟踪比较重视。增大权重会让转向响应更积极；减小权重会降低转向跟踪强度。

## 2. 终止与姿态稳定类惩罚

这类奖励用于减少摔倒、非法终止、身体晃动和姿态倾斜。

### `termination_penalty`

```python
termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200)
```

作用：当 episode 因失败条件终止时给予大惩罚，例如机器人摔倒或发生非法身体接触。

注意：`termination_penalty` 是奖励项；真正的终止条件定义在 `TerminationsCfg` 中。

### `ang_vel_xy_l2`

```python
ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
```

作用：惩罚机器人 base 在 roll/pitch 方向上的角速度，主要抑制身体左右晃动、前后俯仰抖动，以及不稳定的高频姿态变化。

### `flat_orientation_l2`

```python
flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
```

作用：惩罚机器人身体姿态偏离竖直方向，鼓励 base/trunk 保持较平稳、直立的姿态。权重过大可能抑制机器人在台阶、坑洞、坡面上必要的身体倾斜。

## 3. 接触安全与足端行为类奖励

这类奖励约束机器人哪些部位可以接触地形，以及脚在接触地面时应该如何运动。

### `undesired_contacts`

```python
undesired_contacts = RewTerm(
    func=mdp.undesired_contacts,
    weight=-1.0,
    params={
        "threshold": 1,
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"]),
    },
)
```

作用：惩罚非脚部身体部位与地形发生接触。这里的正则表达式排除了 ankle 相关 link，因此脚部允许接触，其他部位接触会被惩罚。

它主要防止膝盖撑地、躯干撞地、手臂或腰部碰撞地形，以及机器人通过非足端接触取巧。

### `feet_slide`

```python
feet_slide = RewTerm(
    func=mdp.feet_slide,
    weight=-0.1,
    params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
        "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    },
)
```

作用：惩罚脚在接触地面时的水平滑动速度，也就是脚已经踩在地上时，不希望它继续在地面上滑。

### `feet_stumble`

```python
feet_stumble = RewTerm(
    func=mdp.feet_stumble,
    weight=-2.0,
    params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")},
)
```

作用：惩罚脚撞到垂直障碍面或发生绊脚。自定义函数中使用的判断大致是：

```python
forces_xy > 4 * forces_z
```

如果脚受到的水平接触力远大于垂直接触力，通常说明脚撞到了障碍物侧面，而不是正常踩到地面。

### `feet_too_near`

```python
feet_too_near = RewTerm(
    func=mdp.feet_too_near,
    weight=-1.0,
    params={
        "threshold": 0.2,
        "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    },
)
```

作用：惩罚双脚距离过近。原始惩罚形式是：

```text
max(0, threshold - distance_between_feet)
```

其中 `threshold = 0.2 m`。这个奖励用于避免双脚过近导致支撑面太窄、双脚交叉或步态塌缩。

## 4. 步态风格类奖励

这类奖励用于塑造双足步态，让机器人形成更稳定、更自然的行走模式。

### `feet_air_time`

```python
feet_air_time = RewTerm(
    func=mdp.feet_air_time_positive_biped,
    weight=0.25,
    params={
        "command_name": "base_velocity",
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
        "threshold": 0.6,
    },
)
```

作用：鼓励双足机器人形成合理的摆腿行为。该奖励在命令速度较小时不会生效；只有当机器人确实需要走动时，才奖励足端腾空/接触模式。直观理解是鼓励机器人一步一步走，而不是拖着脚滑动或双脚一直贴地。

### `feet_air_time_variance`

```python
feet_air_time_variance = RewTerm(
    func=mdp.air_time_variance_penalty,
    weight=-0.7,
    params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")},
)
```

作用：惩罚左右脚腾空时间和接触时间差异过大。自定义函数中计算的是：

```python
var(last_air_time) + var(last_contact_time)
```

这鼓励左右脚步态更均衡。

### `joint_coordination`

```python
joint_coordination = RewTerm(
    func=mdp.joint_coordination_rel,
    weight=-0.2,
    params={
        "coord_joints": [
            ["left_hip_pitch_joint", "right_shoulder_pitch_joint"],
            ["right_hip_pitch_joint", "left_shoulder_pitch_joint"],
        ],
        "coord_signs": [[1.0, 1.0], [1.0, 1.0]],
    },
)
```

作用：鼓励腿和对侧手臂协调摆动。约束关系是：

```text
left_hip_pitch_joint  <-> right_shoulder_pitch_joint
right_hip_pitch_joint <-> left_shoulder_pitch_joint
```

函数比较的是关节相对默认位置的偏移，并惩罚配对关节之间的不协调。

## 5. 能耗、平滑性与执行器限制类惩罚

这类奖励用于避免策略产生高能耗、剧烈抖动、执行器饱和或不自然的控制行为。

### `dof_torques_l2`

```python
dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.5e-7)
```

作用：惩罚关节力矩平方和。这是一个能耗/力矩正则项。由于力矩数值本身可能较大，所以权重非常小。

### `dof_acc_l2`

```python
dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.25e-7)
```

作用：惩罚关节加速度平方和，用于减少高频、剧烈、突变的关节运动。

### `dof_vel_l2`

```python
dof_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
```

作用：惩罚关节速度平方和，用于抑制过快的关节运动和不稳定振荡。

### `dof_pos_limits`

```python
dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
```

作用：惩罚关节位置超过 soft joint limits，用于防止策略依赖极端关节姿态。

### `dof_torques_limits`

```python
dof_torques_limits = RewTerm(func=mdp.applied_torque_limits, weight=-0.01)
```

作用：惩罚执行器力矩限制违规。它和 `dof_torques_l2` 的区别是：

```text
dof_torques_l2 惩罚所有力矩使用；
dof_torques_limits 主要惩罚接近或超过执行器限制的情况。
```

### `action_rate_l2`

```python
action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
```

作用：惩罚连续两步动作变化过大：

```text
||action_t - action_{t-1}||^2
```

用于让策略输出更平滑，减少控制抖动。

## 6. 姿态与默认关节位置正则项

这类奖励通过惩罚特定关节偏离默认姿态，塑造更自然、更稳定的运动。

### `joint_deviation_hip`

```python
joint_deviation_hip = RewTerm(
    func=mdp.joint_deviation_l1,
    weight=-0.1,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"])},
)
```

作用：惩罚 hip yaw 和 hip roll 偏离默认姿态。它不会约束 hip pitch，因此仍然允许腿部前后摆动完成行走。

### `joint_deviation_arms`

```python
joint_deviation_arms = RewTerm(
    func=mdp.joint_deviation_l1,
    weight=-0.3,
    params={
        "asset_cfg": SceneEntityCfg(
            "robot",
            joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*"],
        )
    },
)
```

作用：惩罚手臂相关关节偏离默认姿态。它用于避免手臂乱甩，同时仍然允许在 `joint_coordination` 约束下产生一定的自然摆臂。

### `joint_deviation_waists`

```python
joint_deviation_waists = RewTerm(
    func=mdp.joint_deviation_l1,
    weight=-1.0,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist.*"])},
)
```

作用：强烈惩罚腰部关节偏离默认姿态。这有助于稳定躯干，避免策略通过大幅扭腰来取巧。

## 7. `FINETUNE=True` 时的权重变化

当 `FINETUNE=True` 时，AME 会使用另一套更偏“严格稳定和精细步态”的权重。主要变化如下：

| 奖励项 | 默认权重 | FINETUNE 权重 | 影响 |
| --- | ---: | ---: | --- |
| `dof_torques_limits` | `-0.01` | `-0.05` | 更强地避免执行器力矩限制违规 |
| `action_rate_l2` | `-0.01` | `-0.05` | 动作更平滑 |
| `flat_orientation_l2` | `-2.0` | `-5.0` | 更强地保持身体直立 |
| `feet_air_time` | `0.25` | `0.5` | 更鼓励摆腿和双足步态 |
| `feet_air_time_variance` | `-0.7` | `-2.0` | 更强地约束左右脚步态对称 |
| `feet_slide` | `-0.1` | `-0.3` | 更强地抑制脚底滑动 |
| `feet_stumble` | `-2.0` | `-5.0` | 更强地避免绊脚/撞障碍 |
| `feet_too_near` | `-1.0` | `-5.0` | 更强地避免双脚过近 |
| `joint_coordination` | `-0.2` | `-0.5` | 更强地鼓励手脚协调 |
| `joint_deviation_arms` | `-0.3` | `-0.3` | 不变 |
| `joint_deviation_waists` | `-1.0` | `-1.0` | 不变 |

此外，`FINETUNE=True` 时还会改变 reset 和 command 设置，例如将 heading 固定为 `0.0`。

## 8. 调参参考

| 目标行为 | 主要调整项 |
| --- | --- |
| 提高前向速度跟踪 | 增大 `track_lin_vel_xy_exp` |
| 提高转向跟踪 | 增大 `track_ang_vel_z_exp` |
| 减少身体晃动 | 增大 `ang_vel_xy_l2` 的权重绝对值 |
| 保持躯干更直立 | 增大 `flat_orientation_l2` 的权重绝对值 |
| 减少非足端碰撞 | 增大 `undesired_contacts` 和 `termination_penalty` 的权重绝对值 |
| 减少脚底打滑 | 增大 `feet_slide` 的权重绝对值 |
| 减少绊脚/撞障碍 | 增大 `feet_stumble` 的权重绝对值 |
| 步态更规律 | 增大 `feet_air_time`，并增大 `feet_air_time_variance` 的权重绝对值 |
| 动作更平滑 | 增大 `action_rate_l2` 的权重绝对值 |
| 降低能耗 | 增大 `dof_torques_l2` 的权重绝对值 |
| 减少执行器饱和 | 增大 `dof_torques_limits` 的权重绝对值 |
| 手臂/腰部更接近默认姿态 | 增大 `joint_deviation_arms` 或 `joint_deviation_waists` 的权重绝对值 |

建议调参顺序：

1. 先固定主任务奖励，也就是速度跟踪项。
2. 再调整接触和姿态稳定项，保证机器人不容易摔倒。
3. 然后调整步态风格项，让行走更自然。
4. 最后调整能耗和平滑性项，减少抖动和执行器压力。

不要一次性改太多奖励项，否则很难判断是哪一个奖励造成了行为变化。

## 9. 总体理解

AME 当前奖励设计可以概括为：

```text
主任务：
    跟踪前向速度和 yaw 角速度。

安全性：
    避免摔倒、非法身体接触、脚底滑动和绊脚。

步态风格：
    鼓励双足交替步态、左右脚节奏均衡、手脚协调摆动。

控制正则：
    惩罚过大的力矩、速度、加速度、动作变化和执行器限制违规。

姿态塑形：
    约束 hip yaw/roll、手臂、腰部等关节不要过度偏离默认姿态。
```

这套奖励更适合 **rough-terrain velocity-tracking locomotion**，并不是专门为导航或避障设计的。如果任务目标换成避障、绕障或动态障碍规避，通常需要重新设计主任务奖励和障碍相关奖励。
