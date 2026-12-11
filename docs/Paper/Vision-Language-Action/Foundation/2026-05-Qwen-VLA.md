---
slug: Qwen-VLA
title: "Qwen-VLA: Unifying Vision-Language-Action Modeling across Tasks, Environments, and Robot Embodiments"
tags: [VLA, Foundation, Qwen-VLA, Qwen]
---

논문 및 이미지 출처 : <https://arxiv.org/pdf/2605.30280>

# Abstract

Embodied intelligence 는 흔히 manipulation 및 navigation 과 같은 단일 scenario 또는 task 에 특화된 model 을 통해 연구되며, 이는 능력의 분절과 다양한 task, environment 및 robot embodiment 에 걸친 제한적인 generalization 으로 이어진다. 본 연구에서 저자는 이러한 이질적인 embodied decision-making 문제를 하나의 vision-language-action model 내에서 통합할 수 있는지를 조사한다.

저자는 Qwen 의 vision-language modeling stack 을 perception, understanding 및 reasoning 에서 DiT-based action decoder 를 통한 continuous action 및 trajectory generation 으로 확장하는 unified embodied foundation model 인 Qwen-VLA 를 제시한다. 저자의 접근법은 robot manipulation trajectory, human egocentric demonstration, synthetic simulation data, vision-and-language navigation data, trajectory-centric supervision 및 auxiliary vision-language data 를 포함하는 다양한 data source 에 대한 large-scale joint pretraining recipe 를 채택한다. 하나의 공유 model 내에서 여러 robot platform 을 지원하기 위해, 현재 embodiment 와 control convention 을 명시하는 robot-specific textual description 을 앞에 추가하는 embodiment-aware prompt conditioning 을 도입한다. 또한 manipulation, navigation 및 trajectory prediction 을 통합된 action-and-trajectory prediction framework 로 정식화하여 robot morphology, task family 및 environment 에 걸쳐 transferable visual grounding, spatial reasoning 및 continuous action generation 을 가능하게 한다.

Manipulation, navigation 및 trajectory-centric benchmark 에 대한 실험은 Qwen-VLA 가 task family 와 robot embodiment 전반의 embodied control 을 지원하며, scene layout, background, lighting, object configuration 및 robot embodiment 의 변화에 대해 일관된 multi-task performance 와 out-of-distribution generalization 을 보인다는 것을 보여준다. Unified generalist policy 로서 Qwen-VLA-Instruct 는 LIBERO 에서 97.9%, Simpler-WidowX 에서 73.7%, RoboTwin-Easy/Hard 에서 86.1/87.2%, R2R 에서 69.0% OSR, RxR 에서 59.6% SR 을 동시에 달성한다. 또한 real-world ALOHA 실험에서 평균 OOD success 76.9%, DOMINO dynamic manipulation 에서 zero-shot success rate 26.6% 를 달성한다.

![Figure 1](images/image-117.png)

# 1. Introduction

Embodied intelligence 는 physical world 를 인식하고, natural-language instruction 을 이해하고, spatial 및 temporal context 에 대해 reasoning 하며, 목표를 달성하기 위한 action 을 실행할 수 있는 agent 를 구축하는 것을 목표로 한다. Vision-language model (VLM) 의 최근 발전은 open-world visual understanding 과 language grounding 을 크게 개선했으며, diffusion- 또는 flow-based policy 는 continuous, high-dimensional robot action 을 modeling 하는 데 강력한 잠재력을 보여주었다. 그러나 대부분의 기존 embodied system 은 여전히 좁은 task family, robot embodiment 또는 evaluation setting 에 특화되어 있다. Manipulation model 은 흔히 tabletop 또는 dexterous control 을 위해 학습되며, navigation model 은 indoor environment 의 waypoint 또는 action prediction 을 중심으로 설계된다. 이러한 분절은 task, environment 및 embodiment 간 transfer 를 제한하며, general-purpose vision-language pretraining 과 동일한 방식으로 embodied learning 을 scale up 하기 어렵게 만든다.

핵심 과제는 embodied decision-making 문제가 표면적으로 이질적이라는 점이다. Robot manipulation 에서는 end-effector pose, joint position, gripper state 또는 dexterous-hand configuration 을 예측해야 할 수 있으며, navigation 에서는 waypoint 또는 discrete movement decision 을 예측해야 할 수 있다. Egocentric human demonstration 은 robot control signal 대신 wrist 및 hand trajectory 를 제공할 수 있다. 이러한 task 는 observation format, control frequency, prediction horizon, action dimensionality 및 evaluation protocol 에서도 차이가 난다. 그럼에도 공통된 computational structure 를 공유한다. 즉, embodied agent 는 visual observation, language instruction 및 embodiment-specific constraint 에 conditioning 한 다음 task 에 물리적·의미적으로 부합하는 미래 action 또는 trajectory 를 예측해야 한다. 이러한 관찰은 embodied modeling 에 대한 통합된 formulation 의 동기가 된다. 저자는 이 통찰을 활용하여 manipulation, navigation, egocentric human demonstration 및 vision-language reasoning 을 하나의 vision-language-action model 로 흡수하는 joint pretraining framework 를 설계한다. 그 결과 얻어진 model 은 embodiment 및 task setting 전반에 걸쳐 generalize 한다.

본 연구에서 저자는 이질적인 embodied decision-making 을 위한 unified vision-language-action model 인 Qwen-VLA 를 제시한다. Qwen-VLA 는 광범위한 vision-language benchmark 에서 state-of-the-art performance 를 보여준 Qwen 계열의 natively multimodal backbone 인 Qwen3.5-4B 를 기반으로 구축된다. 이 backbone 은 강력한 fine-grained visual perception, robust referential grounding, multilingual instruction following 및 structured reasoning 능력을 제공하며, 이는 spatial relation 을 해석하고 지칭된 object 를 식별하며 복잡한 multi-step instruction 을 따르는 embodied task 에 중요하다. Backbone 위에 fine-grained continuous action generation 에 특화된 DiT-based flow-matching action decoder 를 부착한다. 서로 다른 embodiment 에 별도의 output head 또는 task-specific architecture 를 설계하는 대신, Qwen-VLA 는 manipulation action, navigation waypoint 및 human egocentric motion 을 공유 action-and-trajectory prediction space 에서 표현한다. 이 설계를 통해 단일 model 이 통합된 inference interface 를 유지하면서 다양한 embodied dataset 으로부터 supervision 을 흡수할 수 있다.

Qwen-VLA 의 핵심 구성 요소는 다양한 embodied 및 vision-language data 에 대한 large-scale joint pretraining 이다. 저자의 pretraining mixture 는 robot manipulation trajectory, human egocentric demonstration, synthetic simulation trajectory, vision-and-language navigation data, spatial grounding data, autonomous-driving VQA, fine-grained embodied action caption 및 general vision-language data 를 포함한다. 이 mixture 는 low-level motor prior 와 high-level semantic reasoning 을 모두 포괄하도록 설계된다.
* Robot trajectory 는 직접적인 action supervision 을 제공한다.
* Egocentric human data 는 scalable real-world manipulation prior 를 제공한다.
* Navigation data 는 long-horizon instruction following 과 exploration 을 도입한다.
* Synthetic simulation 은 controllability 및 out-of-distribution coverage 를 개선한다.
* Vision-language data, i.e., spatial reasoning, referential grounding 및 instruction following 과 같은 embodied-relevant capability 를 위해 선택적으로 sampling 된 data 는 downstream embodied task 를 위한 backbone 의 perception 및 reasoning 기반을 유지하고 강화한다.

Cross-embodiment learning 을 가능하게 하기 위해 저자는 embodiment-aware prompt conditioning 을 도입한다. 각각의 training example 앞에는 robot platform, arm configuration, control convention, control frequency 및 prediction horizon 을 포함하는 현재 embodiment 에 대한 textual description 이 추가된다. 이 prompt 는 model 에 embodiment-specific control semantics 를 알리는 유일한 interface 로 작동한다. Unified action representation 과 결합하면 동일한 action decoder 가 model architecture 를 변경하지 않고 서로 다른 control mode, action dimension 및 temporal horizon 을 처리할 수 있다. 결과적으로 Qwen-VLA 는 platform-specific action convention 을 준수하면서도 이질적인 embodiment 에 걸쳐 공유 visual grounding 및 spatial reasoning 능력을 학습할 수 있다.

이러한 model 을 training 하는 것은 간단하지 않다. VLM backbone 과 action decoder 는 비대칭적인 상태에서 optimization 을 시작하기 때문이다. Backbone 은 이미 large-scale pretraining 을 통해 general-purpose vision-language representation 을 보유하고 있는 반면, DiT action decoder 는 무작위로 initialize 된다. 이 상태에서 단순히 multimodal joint training 을 시작하면 vision-independent decoder learning 에 computation 을 낭비할 수 있고 pretrained representation 이 불안정해질 수 있다. 따라서 저자는 action learning 의 compression 관점에 기반한 staged training recipe 를 채택한다. “빨간 컵을 집어라”와 같은 language instruction 과 embodiment prompt 는 몇 개의 token 으로 task intent 를 압축적으로 encode 하지만, 대응하는 action trajectory 는 수백 개의 high-dimensional joint-position value 에 걸칠 수 있다. 이 dimensionality gap 을 연결하는 것은 structured decompression 문제이다. 저자의 첫 training stage, i.e., text-to-action DiT pretraining (T2A) 은 visual input 이 도입되기 전에 decoder 가 language-conditioned action decompressor 로 기능하도록 학습한다. 이러한 compressed action prior 가 확립되면, continued pretraining 은 이를 visual observation 에 grounding 하고, supervised fine-tuning 은 downstream task 에 특화하며, reinforcement learning 은 closed-loop task success 를 optimize 한다. 이 recipe 는 action-prior compression, visual grounding, task specialization 및 success-driven refinement 를 별개의 stage 로 분리한다.

저자는 robot manipulation, vision-and-language navigation, out-of-distribution generalization 및 cross-embodiment transfer 를 포함하는 여러 embodied setting 에서 Qwen-VLA 를 평가한다. 이 평가는 in-domain task success 를 측정할 뿐만 아니라 unified model 이 object layout, lighting, background, language instruction, sensor noise 및 robot embodiment 의 변화하에서도 generalize 할 수 있는지를 시험하도록 설계된다. 경험적으로 저자의 결과는 이질적인 embodied data 에 대한 large-scale joint pretraining 이 strong multi-task performance 를 달성하며 좁은 specialist training 을 넘어 robustness 를 개선함을 보여준다. 이러한 결과는 manipulation, navigation 및 trajectory-centric embodied task 를 공유 action-and-trajectory prediction 문제의 서로 다른 형태로 취급할 수 있다는 관점을 뒷받침한다.

저자의 contribution 은 다음과 같이 요약된다.
* 저자는 manipulation, navigation 및 egocentric action modeling 을 공유 action-and-trajectory space 내에서 정식화하는 unified vision-language-action model 인 Qwen-VLA 를 도입한다. DiT-based flow-matching policy head 가 결합된 Qwen3.5-4B vision-language backbone 을 기반으로 Qwen-VLA 는 여러 robot platform 및 task family 에 걸친 embodied control 을 지원한다.
* 저자는 여러 robot 의 manipulation trajectory, egocentric human demonstration, synthetic simulation, navigation 및 curated vision-language data 를 포함하는 이질적인 data source 의 large-scale joint pretraining mixture 를 구축한다. 또한 embodiment 별 별도의 policy 없이 다양한 robot platform, control convention 및 prediction horizon 을 하나의 model 로 통합하는 embodiment-aware prompt conditioning 을 제안한다.
* 저자는 action pretraining, multimodal continued pretraining, supervised fine-tuning 및 reinforcement learning 을 포함하는 progressive training recipe 를 설계하여 discrete vision-language token 과 continuous action trajectory 간의 gap 을 연결하는 강력한 policy model 을 구축하고 training stability 와 downstream transfer 를 개선한다.
* 저자는 manipulation, navigation, out-of-distribution robustness 및 cross-embodiment generalization benchmark 전반에서 Qwen-VLA 를 평가한다. 결과는 co-training 과 progressive learning 이 scene, object, lighting 및 embodiment shift 하에서 multi-task performance 를 개선함을 보여준다.

# 2. Unified Embodied Model

## 2.1. Problem Formulation

저자는 robot manipulation, vision-and-language navigation, trajectory prediction 및 human egocentric action modeling 을 포함하는 광범위한 embodied decision-making task 를 연구한다. 이러한 task 가 공유하는 computational structure 에 기반하여 하나의 unified embodied model 내에서 이를 해결할 것을 제안한다. Output format 과 evaluation protocol 의 차이에도 불구하고 모든 task 에서 agent 는 language 를 visual observation 에 grounding 하고 spatial 및 temporal context 에 대해 reasoning 하며 미래 action 또는 trajectory 를 예측해야 한다.

저자는 모든 task 를 unified conditional prediction framework 로 정식화한다. Time step $t$ 에서 model 은 visual context $o_t$, language instruction $x$, embodiment description $e$ 및 optional task identifier $z$ 를 입력받는다.
* $o_t$ 는 하나 또는 여러 image frame, video observation 또는 history window 로 구성될 수 있다.
* $x$ 는 task instruction 을 명시한다.
* $e$ 는 현재 robot platform 및 control convention 을 설명하는 textual prompt 이다.
* $z$ 는 필요한 경우 task family 를 식별한다.

Model 은 prediction horizon $H$ 에 걸쳐 target sequence $y_{t:t+H-1}$ 을 예측하도록 학습된다.

$$
p_\theta(y_{t:t+H-1}\mid o_t,x,e,z).
$$

Target sequence $y_{t:t+H-1}$ 은 task-dependent 하지만 통합된 action-and-trajectory space 에서 표현된다.
* Manipulation task 에서는 end-effector position 과 같은 미래 robot action 에 해당한다.
* Navigation task 에서는 navigation decision 또는 waypoint 를 나타낸다.
* Autonomous driving 또는 motion forecasting 과 같은 trajectory-centric task 에서는 continuous coordinate space 에서 agent 또는 주변 entity 의 정밀한 미래 spatial trajectory 를 나타낸다.
* Egocentric embodied data 에서는 MANO 또는 skeletal joint sequence 와 같은 structured pose space 에 표현된 human body 또는 hand motion trajectory 를 포착한다.

이 unified formulation 은 하나의 model 내에서 이질적인 embodied dataset 에 걸친 joint optimization 을 가능하게 하며, task family 간에 transferable visual grounding, spatial reasoning 및 action generation 을 촉진한다. 이 formulation 은 input 및 output 양쪽 축으로도 확장할 수 있다.
* Input 측면에서는 conditioning context $o_t$ 를 episodic memory 또는 persistent state 로 확장하면 long-horizon planning 과 failure recovery 를 가능하게 할 수 있다.
* Output 측면에서는 action 과 함께 미래 visual state 를 공동 예측하면 action generation 과 world modeling 을 통합하여 agent 가 자신의 action 결과를 예측할 수 있게 한다.

## 2.2. Model Architecture

저자의 model 은 high-level understanding 및 reasoning 을 위한 vision-language backbone 과 fine-grained action generation 을 위한 flow-matching action expert 로 구성된다.

#### Vision-language backbone

저자는 Qwen3.5 를 backbone 으로 채택한다. Qwen3.5 는 early vision-language fusion 으로 학습된 natively multimodal model 이다. Spatial merging 을 사용하는 ViT 가 생성한 visual token 이 text token stream 에 직접 interleave 되어 하나의 transformer 내에서 image, video 및 language 의 통합된 processing 을 가능하게 한다. Hybrid attention design 은 대부분의 layer 에서 gated linear attention 을 사용하고 일정한 간격으로 grouped-query softmax attention 을 결합하여, 필요한 곳에서는 full-precision global reasoning 을 유지하면서 긴 multimodal sequence 를 효율적으로 encode 할 수 있다.

#### Action expert

저자는 robot 및 human embodied data 모두에서 precise action 을 예측하기 위한 action expert 로 single-stream DiT-style flow matching policy 를 부착한다. Action expert 는 VLM hidden state 와 noisy action chunk 를 하나의 sequence 로 concatenate 하고, AdaLN timestep conditioning 및 backbone 과 정렬된 multi-section RoPE 를 사용하는 joint self-attention 을 통해 처리한다. 이러한 decoupled design 은 backbone 의 pretrained capability 를 유지하면서 action expert 가 fine-grained action generation 에 특화되고 embodied action distribution 의 multimodality 와 high-frequency dynamics 를 자연스럽게 처리할 수 있게 한다. Expert 는 flow-matching objective 로 학습되며 inference 시 몇 번의 Euler integration step 으로 action sequence 를 생성하여 low-latency real-time control 을 가능하게 한다.

Action expert 는 총 약 1.15B parameters 를 포함한다.
* 16 개의 DiT block 이 대부분을 차지한다 (각각 70.8M, 합계 1.13B).
* 나머지 parameters 는 raw action dimension 과 DiT latent space 사이를 mapping 하는 action projection MLP (4.9M), VLM hidden state 를 DiT channel dimension 으로 변환하는 linear layer (3.9M), timestep embedding (2.8M) 및 output AdaLN modulation (4.7M) 에 분포한다.

## 2.3. Embodiment-aware Prompt Conditioning

하나의 공유 model 내에서 여러 robot embodiment 를 지원하기 위해, 저자는 각 training example 앞에 현재 platform, arm configuration 및 control convention 을 설명하는 robot-specific textual prompt 를 추가한다. Prompt 는 다음 template 을 따른다.

```text
The robot is {robot_tag} with {single arm / dual arms}[, waist][, and mobile base]. The control frequency is {FPS} Hz. Please predict the next {chunk_size} control actions to execute the following task: {ori_instruction}.
```

Robot tag 와 optional modifier (waist, mobile base) 는 embodiment 별로 설정되며, FPS 와 chunk_size 는 dataset 의 원래 control frequency 및 prediction horizon 을 반영한다. Sec. 3.2 의 Tab. 2 는 저자의 pretraining corpus 에 포함된 대표 robot platform 과 해당 arm configuration 및 action type 을 요약한다.

## 2.4. Unified Action and Trajectory Representation

저자는 tensor interface 와 masking scheme 을 통합하되 모든 embodiment 를 하나의 physical action semantic space 로 강제하지 않는다. 각 dataset 은 embodiment prompt 및 dataset-specific normalization 으로 지정되는 고유한 control convention 을 유지한다. 구체적으로 각 training sample 은 target tensor $Y\in\mathbb{R}^{H\times K}$ 를 제공하며, 여기서 $H$ 는 고정된 prediction horizon 이고 $K$ 는 모든 control mode 에서 공유되는 고정 channel dimension 이다.

#### Control signal types

저자는 두 종류의 continuous control signal 을 포괄한다.
* Manipulation signal 은 delta end-effector position $(\Delta x,\Delta y,\Delta z)$, Euler angle 또는 quaternion 으로 표현된 end-effector rotation, absolute joint position, gripper aperture 및 dexterous-hand joint angle 을 포함한다.
* Navigation trajectory signal 은 VLN convention 을 따르며 waypoint 당 $(\Delta x,\Delta y,\Delta\theta)$ 로 표현되어 ground plane 에서의 relative displacement 및 heading change 를 encode 한다.

서로 다른 physical semantics 에도 불구하고 두 종류 모두 horizon 에 걸쳐 예측되는 real-valued vector 의 sequence 이므로 action expert 는 이들을 동일하게 처리한다.

#### Channel layout

특정 control mode 는 $c\le K$ 개의 channel 을 사용한다. 이 $c$ 개의 task-relevant value 는 $Y$ 의 앞쪽 $c$ 개 dimension 에 배치되며, 나머지 $K-c$ 개 dimension 은 zero-padding 된다. Per-channel binary mask $M\in\{0,1\}^{H\times K}$ 는 어떤 channel 이 valid signal 을 담고 있는지 기록한다. Channel $k<c$ 이고 time step $h$ 가 해당 task 의 chunk length $H_{\text{task}}\le H$ 이내에 있는 경우에만 $M_{h,k}=1$ 이다. 이 scheme 은 embodiment-specific output head 를 요구하지 않는다. 단일 DiT parameter set 이 모든 control mode 를 처리하며, mask 는 padded entry 가 gradient 에 영향을 주는 것을 방지한다.

#### Task-aware conditioning

각 training sample 앞에는 Sec. 2.3 에서 설명한 embodiment-aware prompt 가 추가되며, 이는 robot platform, arm configuration, control frequency 및 prediction horizon 을 명시한다. VLN sample 에서도 마찬가지로 prompt 가 navigation convention 및 waypoint horizon 을 명시한다. 이러한 prompt token 은 VLM backbone 에서 처리되고, 그 hidden state 는 noisy action chunk 와 concatenate 되어 DiT 의 input 으로 제공된다. 따라서 action expert 는 architecture 변경 없이 항상 현재 sample 의 정확한 control specification 에 conditioning 된다.

## 2.5. Training Objectives

저자는 continuous action generation 및 vision-language understanding 을 포괄하는 두 objective 의 weighted sum 을 통해 전체 model 을 end-to-end 로 training 한다.

#### Flow-matching action loss

Continuous control target 을 갖는 모든 sample (manipulation, VLN trajectory waypoint 및 action alignment 이후의 human egocentric data) 에 대해 conditional flow-matching objective 로 action expert 를 supervise 한다. Clean target $Y_0\in\mathbb{R}^{H\times K}$ 와 noise $Y_1\sim\mathcal{N}(0,I)$ 가 주어지면, $\tau\in[0,1]$ 에서 linear interpolant $Y_\tau=(1-\tau)Y_0+\tau Y_1$ 을 구성하고 expert $v_\theta$ 가 conditional velocity field 를 예측하도록 학습한다.

Padding 이 gradient 를 지배하는 것을 방지하기 위해 저자는 두 단계의 averaging 을 갖는 per-channel, per-step loss 를 적용한다. Control mode 가 $c$ 개 channel 및 $H_{\text{task}}$ 개 time step 을 활성화하는 sample 에 대해 $M\in\{0,1\}^{H\times K}$ 를 Sec. 2.4 에 정의된 validity mask 라 하자. 먼저 각각의 active channel $k<c$ 에 대해 mean squared error 를 계산한다.

$$
\ell_k=\frac{\sum_{h=1}^{H}M_{h,k}\left(v_\theta(Y_\tau,\tau\mid o_{1:t},x,e,z)-(Y_1-Y_0)\right)_{h,k}^{2}}{\sum_{h=1}^{H}M_{h,k}},
\tag{1}
$$

그다음 $c$ 개의 active channel 에 걸쳐 균일하게 평균한다.

$$
\mathcal{L}_{\text{act}}=\mathbb{E}_{\tau,Y_0,Y_1}\left[\frac{1}{c}\sum_{k=0}^{c-1}\ell_k\right].
\tag{2}
$$

이러한 two-level averaging 은 특정 embodiment 가 사용하는 channel 수와 무관하게 각 control dimension 이 gradient 에 동등하게 기여하며, padded position 이 완전히 제외되도록 보장한다. Inference 시 action chunk 는 $\tau=1$ 에서 $\tau=0$ 까지 몇 번의 Euler integration step 을 통해 생성된다.

#### Vision-language loss

Backbone 의 multimodal capability 를 유지하고 강화하기 위해 auxiliary vision-language data, fine-grained embodied action caption, autonomous driving VQA 및 general VL pretraining corpus 에 대한 standard next-token prediction loss 를 유지한다.

$$
\mathcal{L}_{\text{vl}}=-\sum_i\log p_\theta(w_i\mid w_{<i},o_{1:t}),
\tag{3}
$$

여기서 $w_i$ 는 text token 이다. 이 objective 는 많은 embodied co-training 하에서도 language grounding 을 안정화하고 perception 및 reasoning skill 의 catastrophic forgetting 을 방지한다.

![Figure 2](images/image-118.png)

#### Joint objective

전체 training loss 는 다음 weighted combination 이다.

$$
\mathcal{L}=\lambda_{\text{act}}\mathcal{L}_{\text{act}}+\lambda_{\text{vl}}\mathcal{L}_{\text{vl}},
\tag{4}
$$

여기서 weight $\lambda_{\text{act}},\lambda_{\text{vl}}$ 은 두 objective 의 gradient magnitude 균형을 맞추도록 조정된다. 각 mini-batch 내에서 고정 sampling ratio 에 따라 모든 task family 의 sample 을 혼합하여 모든 optimization step 이 manipulation, VLN trajectory 및 vision-language signal 로 backbone 과 action expert 를 공동 update 하도록 한다.

# 3. Large-Scale Joint Pretraining

## 3.1. Training Recipe

실용적인 VLA model 은 cognitive backbone 과 motor decoder 의 co-training 을 필요로 하며, 이러한 역할 분담은 biological motor control 에서 대뇌와 소뇌가 수행하는 상호 보완적인 역할과 유사하다. 그러나 실제로 이 두 module 은 매우 비대칭적인 상태에서 training 을 시작한다. VLM backbone 은 이미 강력하게 pretrained 되어 있는 반면, DiT action decoder 는 무작위로 initialize 된다. 이러한 출발점에서 단순한 joint training 은 비효율적이고 불안정하다. Decoder 는 action distribution 의 형태, language 와 embodiment 에 conditioning 하는 방법, 자체 parameterization 의 flow-matching dynamics 및 action 을 vision 에 grounding 하는 방법 등 여러 가지를 동시에 학습해야 한다. 동시에 매 step 에서 image 를 encoding 하는 cost 를 지불해야 한다. 한편 새로운 decoder 에서 발생하는 noisy gradient 는 decoder 가 유용한 action structure 를 학습하기도 전에 pretrained backbone 을 교란할 수 있다.

저자의 staged recipe 는 action learning 에 대한 compression 관점에서 동기를 얻었다. Raw action trajectory 는 dense 하고 high-frequency 이며 embodiment-dependent 하다. 하나의 manipulation episode 에는 수십 개의 degree of freedom 에 걸쳐 수천 개의 joint-position value 가 포함될 수 있다. 그러나 그 근저의 task intent 는 language instruction (“빨간 컵을 집어라”) 과 robot platform 및 control convention 을 명시하는 embodiment prompt 로 압축적으로 포착된다. 이 description 은 몇 개의 token 으로 표현할 수 있다. 이 compressed task description 과 전체 action signal 사이에는 매우 큰 dimensionality gap 이 존재하며, 이를 연결하는 것은 structured decompression 문제이다.

저자는 T2A 를 이러한 decompression map 을 학습하는 것으로 정식화한다. Image 를 제외하고 DiT 를 오직 language-conditioned action prediction 으로 학습하여 decoder 가 전적으로 language 에 의해 indexing 되는 action space 의 structured prior 를 습득하도록 강제한다. 이는 단순한 warm-start 이상의 역할을 한다. Decoder 는 오직 compressed description 을 활용하여 서로 다른 linguistic description 이 action distribution 의 서로 다른 영역을 어떻게 선택하는지, embodiment prompt 가 동일한 task intent 를 platform-specific motor program 으로 어떻게 변조하는지, 그리고 sequence level 에서 전체 action trajectory 의 temporal coherence 및 compositionality 를 학습한다. 이러한 language-indexed action prior 를 갖추면 이후 multimodal training 은 action generation 을 scratch 부터 학습하는 대신 concrete visual observation 에 prior 를 grounding 하는 데 capacity 를 집중할 수 있다.

이 원리에 기반하여 저자는 pretrained Qwen3.5 VLM backbone 위에 다음과 같은 4 단계 training recipe 를 채택한다. (I) text-to-action DiT pretraining (T2A), (II) continued pretraining (CPT), (III) 두 개의 병렬 branch 에서의 supervised fine-tuning (SFT), (IV) reinforcement learning (RL) 이다. 각 stage 는 이전 stage 에서 해소하지 못한 gap 에 의해 정의된다.

#### Stage I: Text-to-action DiT pretraining (T2A)

저자는 VLM 을 freeze 하고 DiT 만 학습한다. 이때 text 와 embodiment prompt $e$ (Sec. 2.3) 에 conditioning 하되 의도적으로 image 를 제외한다. 따라서 decoder 는 순수한 language-to-action decompressor 로 작동한다. 어떠한 visual shortcut 도 없이 압축된 linguistic encoding 만으로부터 high-dimensional action distribution 을 복원해야 한다. 이 과정에서 T2A 는 image 가 도입되기 전에 language 가 action space 의 영역을 선택하고, embodiment prompt 가 platform-specific motor parameterization 을 명시하며, flow-matching dynamics 가 generative process 를 제어하는 structured action prior 를 구축한다.

#### Stage II: Continued pretraining (CPT)

Decoder 를 warm-start 한 상태에서 CPT 는 T2A 가 해결할 수 없었던 문제, 즉 action 을 visual observation 에 grounding 하고 backbone 을 embodied perception 에 적응시키는 데 multimodal capacity 를 집중한다. 저자는 두 module 을 모두 unfreeze 하고 Sec. 3.2 의 이질적인 mixture 로 학습한다. 이 mixture 는 의도적으로 simulation 및 real-robot trajectory 를 결합하여 결과 checkpoint 가 두 domain 을 모두 경험하도록 한다. 이러한 특성은 아래에서 설명하는 post-training stage 에 중요하다. SFT 와 RL 은 어느 domain 으로도 특화될 수 있다.

#### Stage III: Supervised fine-tuning (SFT)

CPT 는 광범위한 cross-embodiment 및 cross-task coverage 를 제공하지만 downstream deployment 에서는 target task distribution 에서 추출한 curated high-quality demonstration 에 model 을 align 하는 것이 유익하다. 저자는 CPT checkpoint 에서 SFT 를 두 개의 병렬 track 으로 분기한다.
* 첫 번째 track 은 embodiment-balanced 및 task-balanced sampling 하에서 visual question answering, spatial grounding, manipulation 및 navigation 을 포함하는 이질적인 task 에 대해 model 을 공동 fine-tuning 하는 multi-task SFT 를 수행한다.
* 두 번째 track 은 real-world robot deployment 를 위해 자체 teleoperation data 로 CPT checkpoint 부터 fine-tuning 하여 CPT 의 cross-domain prior 가 physical hardware 로 transfer 되는지를 시험한다.

#### Stage IV: Reinforcement learning (RL)

SFT 는 demonstration 에 대한 likelihood 를 optimize 하지만 궁극적으로 중요한 것은 closed-loop task success 이며, 이는 실행된 trajectory 의 특성으로서 어떠한 imitation objective 도 직접 optimize 할 수 없다. Multi-task SFT checkpoint 에서 시작하여 RL 은 단일 simulation environment (SimplerEnv) 에서만 수집한 sparse binary success reward 로 policy 를 fine-tuning 하여 최종 model 인 Qwen-VLA-Instruct 를 생성한다. 이러한 의도적으로 좁은 RL setup 은 한 simulation environment 에서 얻은 task-success 개선이 다른 out-of-distribution environment 로 transfer 될 수 있는지를 시험한다.

## 3.2. Pretraining Data

Pretraining corpus 의 quality 와 diversity 는 cognitive backbone 및 motor decoder 가 embodiment 와 task family 에 걸쳐 얼마나 잘 co-adapt 하는지를 직접 결정한다. 저자는 model 에 광범위한 embodied perception, spatial reasoning 및 action generation 능력을 부여하기 위해 크고 이질적인 pretraining mixture 를 구축한다. 이 mixture 는 robot manipulation trajectory, human egocentric demonstration, synthetic simulation data, navigation 및 trajectory-centric data, auxiliary vision-language data 의 5 가지 data family 를 포괄한다. Tab. 1 은 각 source 의 구성 및 sampling weight 를 요약한다.

![Table 1](images/image-119.png)

### 3.2.1. Robotics Manipulation Trajectories

Real 및 simulated robot manipulation trajectory 는 저자의 pretraining corpus 의 핵심을 이루며 전체 pretraining mixture 의 약 74.2% 를 차지한다. Data 는 다양한 robot embodiment 에 걸쳐 tabletop manipulation, mobile manipulation, bimanual task 및 dexterous hand control 을 포괄한다.

#### Public datasets

Data scale, diversity 및 cross-embodiment generalization 을 개선하기 위해 저자는 RobotSet, Galaxea, AgiBot World, RoboCOIN, RoboMIND V1/V2, RDT-1B, DROID, BridgeData V2, RH20T, RT-1 및 BC-Z 를 포함하는 공개 real-robot dataset 의 광범위한 mixture 로 학습한다. 이러한 dataset 은 tabletop manipulation, mobile manipulation, bimanual manipulation, dexterous hand control 및 in-the-wild task execution 을 포함한 다양한 robotic setting 을 포괄하며, 이질적인 embodiment 및 task scenario 에 걸쳐 10,000 시간 이상의 interaction data 에 이른다. 이 large-scale mixture 는 robot morphology, camera viewpoint, object category, background, language instruction 및 action distribution 에 대해 상호 보완적인 supervision 을 제공하여 특정 embodiment 또는 environment 에 대한 overfitting 을 줄이고 distribution shift 하에서 robustness 를 개선한다.

Real-robot data 에 더하여, 다양한 virtual environment 에서 motion planning 을 통해 생성된 InternData-A1 및 GR00T-X-Embodiment-Sim 의 simulation-based manipulation trajectory 를 포함한다. 이러한 simulated trajectory 는 특히 long-tail object configuration 및 task layout 에 대해 scene 과 object diversity 를 확장한다. Training 전에 모든 real 및 simulated dataset 은 원래 task semantics 를 유지한 채 curated 되고 통합된 observation-action format 으로 변환되어 이질적인 robot experience 에 대한 scalable training 을 가능하게 한다.

#### Proprietary datasets

저자는 다양한 manipulation task 및 robot platform 을 포괄하는 자체 수집 real-robot trajectory 1,000 시간 이상을 추가하며, 이들은 전체 pretraining mixture 의 약 20% 를 차지한다. 또한 Sec. 3.2.3 에 제시한 scalable simulation pipeline 을 사용하여 8M 개 이상의 synthetic simulation trajectory 를 생성한다. 이는 mixture 의 추가 3.7% 를 차지하며 real-robot teleoperation 만으로 포괄할 수 있는 범위를 넘어 scene, object 및 task configuration 의 diversity 를 크게 확장한다.

#### Embodiment-aware prompt conditioning

Sec. 2.3 에서 설명했듯이 각 training example 앞에는 현재 platform, arm configuration 및 control convention 을 명시하는 robot-specific prompt 가 추가된다. Tab. 2 는 pretraining corpus 의 대표 embodiment 를 해당 arm configuration 및 action type 과 함께 나열한다.

![Table 2](images/image-120.png)

#### Action representation

서로 다른 dataset 은 서로 다른 action convention 을 채택한다. 일부는 Cartesian space 에서 absolute end-effector pose 를 제공하며, 다른 일부는 delta end-effector command 를 제공하고, 또 다른 일부는 absolute 또는 relative joint-space control signal 을 사용한다. 저자는 공유 representation 으로 변환하는 대신 각 dataset 의 원래 action format 을 유지하고 embodiment-aware prompt conditioning 으로 model 에 현재 control convention 을 알린다.

모든 action dimension 은 quantile statistics 를 사용하여 dataset 별로 normalize 된다. Dataset $k$ 의 각 action dimension $d$ 에 대해 전체 trajectory 에 걸친 1st 및 99th percentile $q_{01}^k$ 와 $q_{99}^k$ 를 계산하고 linear mapping 을 적용한다.

$$
\tilde{a}_d=2\cdot\frac{a_d-q_{01}^k}{q_{99}^k-q_{01}^k}-1,
\tag{5}
$$

결과를 $[-1,1]$ 로 clipping 한다. 이러한 per-dataset quantile normalization 은 각 source 내의 relative motion structure 를 유지하면서 embodiment 및 action space 간 scale 차이를 제거한다.

#### Language instructions

Language instruction 은 원래 dataset annotation 과 data 와 함께 제공되는 model-generated caption 의 조합에서 얻는다. 모든 instruction 은 quality filtering 및 consistency checking pipeline 을 거친다. Language annotation 이 관찰된 motion 과 일치하지 않는 trajectory 는 제거되어 다양한 source 에 걸쳐 신뢰할 수 있는 language–action alignment 를 보장한다.

Action-labeled data 외에 fine-grained embodied video–caption pair (Sec. 3.2.5 에서 설명) 를 auxiliary vision-language supervision 으로 포함한다. 이러한 dense language signal 은 coarse task label 과 robot behavior 에 대한 풍부한 semantic description 사이의 gap 을 연결하여 inference 시 model 이 보다 광범위한 natural-language instruction 으로 generalize 하도록 한다.

#### Camera view representation

많은 robot dataset 은 여러 camera viewpoint 에서의 observation 을 동시에 제공한다. e.g., head-mounted egocentric camera 와 함께 하나 또는 두 개의 wrist-mounted camera 를 제공한다. Model 에 view provenance 를 명시적으로 알리기 위해 저자는 token stream 내의 각 image 를 view-specific boundary token 쌍으로 감싼다.

```text
<|tag_start|> 〈image〉 <|tag_end|>
```

여기서 tag 는 camera source 를 식별한다. e.g., ego, cam_left_wrist 또는 cam_right_wrist 이다. 명시적 view label 을 사용하면 VLM backbone 이 view-aware representation 을 형성하고 action expert 가 action 을 생성할 때 각 viewpoint 에 선택적으로 attend 할 수 있으며, 어떠한 architecture 변경이나 추가 input channel 도 요구하지 않는다.

#### Data cleaning

저자는 corrupted 또는 missing frame 을 가진 trajectory, 정적인 recording 을 나타내는 near-zero-variance action sequence 및 비정상적인 길이의 episode 를 제거하기 위해 multi-stage filtering pipeline 을 적용한다. 명시적인 action label 이 없는 dataset 에 대해서는 proprioceptive state sequence 에 대한 finite difference 를 통해 pseudo-action 을 복원한다.

### 3.2.2. Egocentric Human Data

Teleoperated robot trajectory 와 비교하여 egocentric human demonstration 은 더 풍부하고 scalable 한 real-world manipulation experience 의 source 를 제공한다. 인간은 매일 open-world environment 에서 다양한 object 와 상호 작용하며 robot teleoperation 보다 훨씬 넓은 범위의 scene, object 및 task semantics 를 포괄하는 dexterous manipulation behavior 를 자연스럽게 생성한다. 최근 연구는 large-scale egocentric human video 에 대한 training 이 vision-language-action model 에 더욱 풍부한 manipulation prior 를 부여하고 downstream robot task 에 대한 generalization 을 개선한다는 것을 입증한다. 이러한 발견에 기반하여 저자는 model 에 robot trajectory data 를 보완하는 광범위한 manipulation prior 를 제공하기 위해 다양한 egocentric human manipulation dataset (전체 pretraining mixture 의 6.0%) 을 포함한다.

#### Data sources

저자의 egocentric corpus 는 공개된 4 개의 dataset 에서 얻으며, 각각 task diversity, scene variety 및 annotation granularity 측면에서 상호 보완적인 coverage 를 제공한다.
* 저자는 VITRA 가 처리한 Ego4D 및 EPIC-KITCHENS subset 을 채택한다. VITRA 는 자동화된 pipeline 을 적용하여 egocentric human video 를 atomic manipulation trajectory 로 segment 하고 frame-wise 3D hand 및 camera motion trajectory 와 함께 fine-grained language annotation 을 생성한다.
* EgoDex 는 Apple Vision Pro 로 촬영한 large-scale dexterous manipulation dataset 으로, 194 개의 다양한 tabletop task 에 걸쳐 paired 3D hand 및 finger tracking 을 포함하는 829 시간의 egocentric video 로 구성된다.
* EgoVerse 는 1,965 개 task 와 240 개 scene 에 걸쳐 1,300 시간 이상을 포괄하는 collaborative egocentric demonstration platform 으로, standardized format 과 manipulation-relevant annotation 을 갖는다.
* Xperience 는 depth, hand 및 body motion capture, hierarchical language annotation 과 함께 동기화된 first-person recording 을 제공하는 large-scale egocentric multimodal dataset 이다.

#### Action representation

Model 은 임의의 time step 에서 egocentric image 를 language instruction 과 함께 입력받고 고정 prediction horizon 에 걸쳐 미래 bimanual wrist motion 및 hand articulation 으로 구성된 action chunk 를 예측한다. 각 hand 에 대해 wrist motion 은 initial frame 에 대한 미래 time step 의 wrist coordinate frame 의 $\mathrm{SE}(3)$ transformation 으로 표현된다. Training 동안 이러한 relative action 은 translation vector 와 axis-angle rotation 으로 표현되어 hand 당 6 개의 wrist action dimension 을 갖는다.

Hand articulation 을 압축적으로 표현하기 위해 저자는 모든 human dataset 에 걸쳐 hand 의 45-dimensional axis-angle joint pose 에 principal component analysis (PCA) 를 수행하고 처음 10 개 principal component 의 weight 를 유지한다. Eigengrasp 라고 명명된 이 low-dimensional coefficient 는 per-joint redundancy 를 제거하면서 human hand-pose variation 의 지배적인 mode 를 포착한다. Model 은 각 hand 에 대해 relative wrist action 및 10 개의 eigengrasp coefficient 를 예측하여 egocentric human data 에 대해 time step 당 총 32 개의 action dimension 을 생성한다.

### 3.2.3. Synthetic Simulation Data

Embodied supervision 의 coverage, controllability 및 robustness 를 개선하기 위해 저자는 두 가지 상호 보완적인 구성 요소를 갖는 large-scale synthetic simulation data pipeline 을 구축한다.
* Vision-language-action data: model 이 task instruction 과 image observation 모두로부터 action 을 예측한다.
* Language-action data: model 이 오직 language 로부터 action 을 예측한다.

이 두 supervision source 는 서로 다르지만 시너지 효과를 갖는 역할을 수행한다. Text-only component 는 model 이 visual appearance 에 의존하지 않고 high-level task abstraction 및 language-action regularity 를 습득하도록 장려하는 반면, vision-conditioned component 는 이러한 abstraction 을 현실적인 perceptual observation, scene variation 및 embodied interaction dynamics 에 grounding 한다. 저자는 simulation environment 를 위해 IsaacLab 을, collision-avoidance motion planning 을 위해 cuRobo 를 기반으로 pipeline 을 개발했다.

#### Vision-language-action data

Vision-conditioned synthetic data 에 대해 저자는 ROBOINF 의 내부 초기 version 을 사용하여 standard VLA-style supervision 을 생성한다. 여기서 model 은 language instruction 및 image observation 을 input 으로 받고 robot action 을 output 으로 예측한다. ROBOINF 는 manipulation scene 을 구축하고, scene-conditioned task 를 생성하며, 실행 가능한 success check 를 합성하고, simulator feedback 을 통해 robot motion program 을 생성하며, domain randomization 하에서 성공적인 trajectory 를 rollout 한다. Pipeline 의 전체 기술적 세부 사항은 저자의 ROBOINF blog post 에 제공되므로 여기서는 dataset composition 및 diversity 만 요약한다.

이번 release 에서는 단순화를 위해 random-placement scene generation setting 에 집중한다. 저자는 20 개의 tabletop scene 을 구축하고 각각 10 가지의 서로 다른 object initial-pose configuration 으로 augment 하여 200 개의 base scene configuration 을 얻는다. 이러한 scene 은 물리적으로 타당한 tabletop layout 에 배치된 다양한 일상 object 를 포함하며 manipulation 에 다양한 visual 및 spatial context 를 제공한다.

이러한 scene 위에 short- 및 long-horizon behavior 를 포괄하는 450 개의 manipulation task 를 생성한다. Short-horizon task 는 일반적으로 “초록색 스테이플러 두 개를 나란히 놓아라”와 같이 소수의 primitive manipulation step 을 포함한다. Long-horizon task 는 여러 순차적인 interaction 또는 더 많은 compositional reasoning 을 필요로 한다. e.g., “음료들을 한데 모으고 청소용 스펀지는 따로 두어라”와 같이 robot 이 여러 object 를 순차적으로 조작해야 한다. Fig. 3 에 나타나듯이 이러한 task mixture 는 확장된 temporal horizon 에 걸쳐 atomic manipulation skill 과 higher-level instruction-following pattern 모두에 model 을 노출한다.

각 task 에 대해 서로 다른 environment 및 execution augmentation 을 갖는 300 개의 successful trajectory 를 생성한다. Rollout 동안 lighting, camera pose, background, table texture, robot initial state, object initial pose 및 stiffness, damping 과 같은 controller dynamics 를 포함하는 visual, geometric 및 control-related factor 를 randomize 한다. Visual randomization 에서는 약 3K 개의 background 와 1K 개의 table texture 로 이루어진 대규모 pool 에서 sampling 한다. Camera pose, robot state, lighting 및 controller parameter 와 같은 다른 factor 는 합리적인 범위를 수동으로 정의하고 해당 범위에서 variation 을 sampling 한다. 이러한 augmentation 은 appearance, viewpoint, layout 및 low-level execution dynamics 의 distribution shift 에 대한 robustness 를 개선하도록 설계된다.

이렇게 생성된 data 의 유용한 특성은 trajectory 가 자연스럽게 intermediate stage 로 분해되는 motion-planning program 에서 생성된다는 점이다. 따라서 Fig. 3 에서와 같이 각 full trajectory 를 여러 subtask trajectory 로 추가 segment 한다. 이는 여러 temporal granularity 에서 supervision 을 제공한다. Full trajectory 는 더 긴 horizon 에 걸쳐 high-level instruction 을 따르도록 model 을 학습시키며, subtask trajectory 는 더 짧은 atomic behavior 및 intermediate goal 에 model 을 노출한다. 저자는 이 mixture 가 model 이 high-level language instruction 과 이를 완료하는 데 필요한 lower-level action segment 를 더 잘 연결하는 데 도움이 될 것으로 기대한다.

전반적으로 vision-conditioned synthetic data 는 subtask segment 를 포함한 359,848 개의 full successful trajectory 를 포함한다. 그 결과 얻어진 dataset 은 다양하고 controllable 하며 자동으로 검증된 large-scale VLA supervision source 를 제공하여 real-world demonstration 을 보완하고 task type, visual condition 및 execution variation 에 걸친 model 의 generalization 을 개선한다.

![Figure 3](images/image-121.png)

#### Language-action data

저자는 상호 보완적인 supervision source 로 text-only action dataset 을 추가로 구축한다. 이 component 의 목표는 visual observation 을 도입하기 전에 광범위한 manipulation intent 와 action pattern 에 model 을 노출하여 language-action joint space 에서 generalization 을 장려하는 것이다. 구체적으로 저자는 simulation 에서 robot 이 실행할 수 있는 다양한 atomic 및 compositional manipulation task 를 고안하고 image input 없이 robot-state-centric pipeline 을 사용하여 대응하는 trajectory 를 생성한다. 이 data 는 주로 semantic 및 behavioral pretraining 의 한 형태로 기능하여 model 이 오직 language instruction 으로부터 object 이동, 그룹화, 분리, 정렬, 회전, 쌓기 및 재배열과 같은 일반적인 task structure 를 포착하도록 돕는다.

구체적으로 저자는 핵심 single-arm manipulation primitive 를 포괄하는 6 가지 task template family 를 정의한다. Pick-and-place, linear pushing, linear pulling, repositioning 을 동반한 rotation, viewpoint 방향으로의 rotation 및 두 object 의 위치 교환이다. 각 template 은 canonical motion structure 를 encode 하면서 instance 간 spatial parameter 및 natural-language description 을 randomize 한다. Instruction 은 template-specific vocabulary 의 verb, preposition, object name 및 spatial reference 로부터 절차적으로 구성되어 동일한 underlying behavior 에 대한 다양한 description 을 생성한다 (e.g., “사과를 용기 안에 놓아라”, “스펀지를 target location 으로 이동시켜라”). 이 설계는 task coverage 와 difficulty 에 대한 정밀한 control 을 제공하면서도 수백만 개의 trajectory 로 scale up 할 수 있을 만큼 단순하다.

Embodiment-specific kinematics 및 workspace geometry 의 폭넓은 coverage 를 보장하기 위해 서로 다른 degree of freedom, arm morphology 및 reachable workspace 를 포괄하는 6 개의 single-arm robot configuration (Franka Panda, UR10e, UR5e, Kinova Gen3, TM12 및 xArm7) 에서 6 가지 task template 을 모두 instantiate 한다. 각 robot–task pair 에 대해 약 200K 개의 trajectory 를 생성하여 전체적으로 약 7.2M 개의 trajectory 와 14,000 시간 이상의 simulated robot trajectory data 를 얻는다. Trajectory synthesis 는 physics simulation 또는 scene rendering 없이 진행된다. 각 instance 에 대해 robot 의 reachable workspace 범위 내에서 end-effector goal pose 를 sampling 하면서 position, orientation 및 inter-pose distance 를 randomize 하고, GPU-accelerated batch motion planner 를 사용하여 collision-free joint-space path 를 계산한다. Generation pipeline 은 여러 GPU 에 걸쳐 parallelize 되며 각 worker 는 독립적으로 target configuration 을 sampling 하고 motion 을 planning 하며 successful trajectory 를 기록한다. Planner 가 필요한 모든 motion segment 에 걸쳐 feasible 하고 collision-free 한 solution 을 생성한 kinematically valid trajectory 만 유지된다.

각 trajectory 는 50 Hz 에서 joint position, joint velocity, end-effector pose (position 및 orientation) 및 gripper state 를 기록하며 training 동안 다양한 action representation 과 control mode 를 지원할 수 있는 풍부하고 유연한 supervision signal 을 제공한다.

Training 동안 이 dataset 은 Stage I T2A pretraining (Sec. 3.1) 의 주된 corpus 로 기능하며, visual grounding 이 도입되기 전에 language–action correspondence 에 대해 DiT action decoder 를 initialize 한다. Visual conditioning 없이 크고 다양한 language–action pair 에 decoder 를 노출하여 이 component 는 visual shortcut 을 사전에 방지하고 downstream vision-conditioned training stage 로 transfer 되고 이를 보완하는 강력한 action prior 를 구축한다.

### 3.2.4. Navigation data

저자는 풍부한 visual information 이 결합된 long-horizon trajectory 가 특징인 Navigation data (7.5%) 를 포함한다. Mobile robot 은 plane 에서의 translation 및 vertical axis 에 대한 rotation (heading angle) 의 3 degree of freedom 을 갖는 것으로 가정한다. Navigation data 는 navigation video (2 FPS 로 sampling), instruction 및 trajectory information 으로 구성되어 instruction following, object searching 및 target tracking 과 같은 mobile capability 를 model 에 함께 부여한다.

* **Instruction following:** Instruction-following navigation data (4.3%) 는 다양한 navigation horizon 및 instruction granularity 를 포괄한다. 이러한 episode 에서 mobile robot 은 motion primitive (e.g., 앞으로 이동, 오른쪽/왼쪽으로 회전, 정지) 와 textual landmark 를 혼합한 command 를 실행해야 한다. 이 data 는 model 이 navigation history 를 주어진 instruction 과 align 하고 이후 trajectory 를 예측하도록 장려한다.
* **Object searching:** Object-searching data (2.3%) 는 robot 이 large-scale indoor environment 내에서 text 로 설명된 object 를 찾는 navigation history 에서 얻는다. Robot 은 target 을 찾기 위해 효율적으로 exploration 하면서 이전에 이동한 영역을 기억해야 한다. 이러한 episode 는 model 의 long-horizon exploration 및 identification 능력을 강화한다.
* **Target tracking:** Target-tracking data (1.0%) 는 robot 이 indoor space 에서 이동하는 target (e.g., 설명된 사람) 을 따라가면서 안전한 following distance 를 유지하고 target 을 시야 안에 두는 episode 로 구성된다. 결과 trajectory 는 reactive motion adjustment 와 회전 또는 occlusion 에 의해 촉발된 longer-horizon path decision 을 결합한다.

### 3.2.5. Vision-language data

저자는 semantic grounding, fine-grained instruction following 및 general visual reasoning 을 강화하기 위해 auxiliary vision-language supervision (합계 8.5%) 을 추가로 포함한다.

#### Fine-grained embodied action caption

대부분의 기존 robot dataset 은 coarse task-level label (e.g., “도자기 그릇을 집어라”) 만 제공하며, 이는 precise action prediction 에 충분하지 않다. 동일한 label 이 매우 서로 다른 execution strategy (e.g., 왼쪽에서 grasping 하는 것과 오른쪽에서 grasping 하는 것, 시계 방향과 반시계 방향으로 회전하는 것) 에 대응할 수 있기 때문에 policy learning 과정에서 ambiguity 가 발생한다. Video generation 에서의 fine-grained text control 에 영감을 받아, 저자는 language 를 각 개별 episode 에 밀접하게 결합하는 dense action description 을 구축한다.

다양하면서도 관리 가능한 annotation set 을 구축하기 위해 모든 task category 에 걸쳐 주요 open-source manipulation dataset 에서 episode 를 추출하고 clustering-based selection strategy 를 적용한다. 각 task 내 episode 는 해당 action information 에 따라 grouping 되고, 폭넓은 coverage 를 보장하기 위해 대표적인 episode 를 sampling 한다. 각 선택된 episode 는 action primitive, actor identity, object recognition 및 disambiguation, contact region, source 및 target location, trajectory 및 orientation, gripper state, body motion 의 13 개 dimension 에 대해 annotate 된다.

저자는 annotation 을 위해 two-stage pipeline 을 사용한다.
* 첫 번째 stage 에서 vision-language model (Qwen3.6-plus) 은 video 를 시청하고 조작되는 object 와 함께 coarse action sequence 를 추출한다.
* 두 번째 stage 에서 미세한 motion detail 을 보존하기 위해 video 를 frame 으로 densely sampling 한다. 이후 model 은 첫 번째 stage 의 output 에 conditioning 하여 이 frame 을 다시 시청하고 contact point, spatial relationship 및 motion trajectory 로 강화된 fine-grained step-by-step description 을 생성한다.
* Multi-view dataset 에 대해서는 close-up 또는 다른 perspective 에서만 보이는 detail 을 수정하기 위해 wrist- 또는 side-camera footage 를 포함하는 추가 refinement pass 를 수행한다.
* 마지막으로 모든 생성 caption 은 human annotator 에 의해 검토 및 수정된다.

이 pipeline 은 약 48,000 개의 fine-grained video–caption pair (pretraining mixture 의 0.2%) 를 생성한다. Tab. 3 은 동일한 episode 에 대해 coarse label 과 저자의 fine-grained caption 을 대비한다.

![Table 3](images/image-122.png)

Annotated data 를 기반으로 저자는 embodied action captioning 에 특화된 VLM 을 추가로 fine-tuning 한다. 또한 ground-truth annotation 에서 유도한 QA pair 와 caption quality 를 평가하기 위한 scoring rubric 으로 구성된 companion evaluation benchmark 를 설계한다.

#### Autonomous driving VQA

저자는 visually grounded, decision-oriented supervision 의 상호 보완적인 source 로 autonomous-driving visual question-answering data (2.4%) 를 포함한다. 이 mixture 는 4 가지 transferable capability 에 집중한다.
* **Temporal scene understanding:** Driving scene 은 ego-motion, dynamic agent 및 변화하는 hazard 에 따라 전개된다. Event understanding 및 future-state prediction 을 강화하기 위해 LingoQA, DriveAction 및 MMAU 를 포함한다.
* **Surround-view spatial reasoning:** Multi-camera observation 은 wide-field geometric context 를 제공한다. 다양한 vehicle, sensor 및 road layout 에 걸쳐 viewpoint-robust localization 및 spatial-relation understanding 을 개선하기 위해 Impromptu-VLA, nuScenes-QA, nuScenes-MQA, MapLM 및 WaymoQA 를 포함한다.
* **Language-grounded localization:** Embodied agent 는 action 을 수행하기 전에 language 를 object, region 및 spatial relation 에 연결해야 한다. Object-level grounding 및 region-aware question answering 을 위해 CODA-LM, Talk2Car, DrivingVQA, DriveLM, W3DA 및 GRAID 를 포함한다.
* **Planning-aware reasoning:** 안전한 decision making 은 perception 을 route, lane 및 trajectory constraint 에 연결하는 것을 필요로 한다. Maneuver selection 및 future trajectory prediction 에 대한 supervision 을 제공하기 위해 Bench2Drive-VL, DriveGPT4, OmniDrive, Senna, NAVSIM-RecogDrive 및 NAVSIM-Traj 를 포함한다.

Pretraining 에 앞서 모든 data source 는 통합 conversational format 으로 standardize 된다. Multiple-choice annotation 을 free-form QA supervision 으로 변환하고 bounding box 를 1000-scale coordinate system 으로 normalize 한다. 또한 multi-frame sample 에는 temporal order 를 유지하기 위해 frame tag 를 부여하며, surround-view sample 에는 camera identity 를 명시적으로 나타내기 위해 view tag 를 부여한다. 종합적으로 이러한 structured source 는 object-centric grounding, temporal state estimation, intent prediction 및 goal-conditioned decision-making 에 transferable supervision 을 제공한다. 이는 embodied pretraining 에 활용되는 manipulation 및 navigation data 를 포괄적으로 보완한다.

#### Spatial grounding

저자는 object-level spatial understanding 을 강화하기 위해 2D bounding box grounding data (2.5%) 를 포함한다. 정확한 spatial grounding 은 model 이 instruction 에 명시된 description 으로부터 task-relevant object 를 localize 해야 하는 language-conditioned manipulation 의 전제 조건이다.

#### General vision-language data

Embodied VLA pretraining 동안 robust visual perception 및 language grounding 을 유지하기 위해 저자는 주된 action-centric dataset 을 curated general vision-language data mixture (전체 token 의 3.4%) 로 보완한다. 이 auxiliary mixture 는 명시적으로 다음을 포함한다.
* Image–text alignment 를 위한 captioning data
* World knowledge retention 을 위한 knowledge-oriented VQA 및 visual reasoning
* Fine-grained textual perception 을 위한 OCR 및 text-grounding sample
* 안정적인 cross-modal alignment 를 위한 interleaved instruction-following data
* Object-level language grounding 을 위한 일반적인 grounding task (e.g., referring expression, spatial relation prediction)

중요하게도 embodied reasoning 을 더 잘 지원하기 위해 이 mixture 내에서 video-centric, spatial-relation 및 3D-aware supervision 의 weight 를 전략적으로 높인다. 종합적으로 이러한 general vision-language objective 는 catastrophic forgetting 을 완화하고 foundational world-knowledge prior 를 유지하며 language-conditioned embodied perception 의 robustness 를 향상한다.

# 4. Post-Training

T2A 와 CPT 의 large-scale pretraining 은 광범위한 cross-task 및 cross-embodiment generalization 을 보여주는 generalist vision-language-action model 인 Qwen-VLA-Base 를 생성한다. 이러한 폭넓은 coverage 는 model 에 다양한 knowledge 를 제공하지만, 아직 특정 downstream task 에서 신뢰할 수 있는 closed-loop control 에 필요한 precision 을 제공하지는 않는다. 이 gap 을 연결하기 위해 저자는 base model 을 정확한 task execution 에 특화시키는 2 단계 post-training procedure 를 도입한다.
* Multi-task supervised fine-tuning (SFT) stage: embodiment-balanced 및 task-balanced sampling 하에서 visual question answering, spatial grounding, manipulation 및 navigation 을 포함하는 이질적인 task 에 대해 VLM backbone 과 action expert 모두를 공동으로 fine-tuning 한다.
* Reinforcement learning (RL) stage: SFT checkpoint 에서 initialize 하며, simulation 의 on-policy rollout 으로부터 얻은 task-success-driven reward 에 대해 직접 optimize 함으로써 policy 를 더욱 개선하여 최종 model 인 Qwen-VLA-Instruct 를 생성한다.

두 stage 모두에서 vision-language backbone 및 action decoder 에 대한 별도의 group-wise schedule 을 갖는 cosine-decayed learning rate 와 pretraining 에서와 일관된 gradient clipping 을 사용한다. 각 stage 의 구체적인 data 와 method 는 이후 section 에서 상세하게 설명한다.

## 4.1. Multi-Task Supervised Fine-Tuning

#### Data

SFT data mixture 는 general vision-language sample, vision-language navigation episode 및 robotic manipulation demonstration 의 세 가지 category 로 구성된다.
* 먼저 fine-tuning 전반에 걸쳐 backbone 의 visual understanding 을 유지하기 위해 visual question answering, spatial grounding 및 action captioning 을 포괄하는 vision-language sample set 을 curate 한다.
* 두 번째로 single-arm, dual-arm 및 humanoid robot 을 포괄하는 다양한 platform 에 걸친 trajectory 를 포함하는 robotic manipulation demonstration 을 simulation 에서 수집하며, 모두 chunk 당 16 action step 의 prediction horizon 을 사용한다. Pretraining (Sec. 2.3) 에서 사용한 것과 동일한 embodiment-aware prompt design 에 따라 모든 training sample 의 앞에는 robot platform, arm configuration, control frequency 및 prediction horizon 을 명시하는 textual prompt 가 추가된다.
* 세 번째로 다양한 indoor scene 및 instruction style 을 포괄하는 continuous control environment 에서 vision-language navigation episode 를 수집한다. Chunk 당 8 waypoint 의 prediction horizon 으로 성공적으로 완료된 episode 만 유지한다.

#### Objective

SFT stage 는 두 가지 loss, 즉 vision-language token 에 대한 next-token prediction 및 action token 에 대한 flow matching 을 공동으로 optimize 한다. Loss weight 는 vision-language next-token prediction 에 대해 0.1, manipulation 및 navigation action prediction 모두에 대해 1.0 으로 설정하여 model 이 language 및 visual understanding 을 유지하면서 gradient capacity 를 action generation 에 집중하도록 한다.

## 4.2. Reinforcement Learning

Likelihood-based SFT 는 policy 가 demonstration 을 얼마나 잘 imitate 하는지를 측정하는 surrogate 를 optimize 하지만, embodied control 에서 궁극적으로 중요한 quantity 는 closed-loop task success, 즉 실행된 trajectory 가 goal 을 달성하는지 여부이다. 이러한 두 objective 는 서로 괴리될 수 있다. Policy 가 plausible action 에 높은 likelihood 를 부여하더라도 자체 output 이 state distribution 을 demonstration support 밖으로 이동시킬 경우 실패할 수 있다. RL stage 는 policy 자체가 rollout 한 trajectory 에 대해 task-success-driven reward 를 직접 optimize 함으로써 이 gap 을 해소하고 최종 model 을 생성한다. 저자는 RLinf framework 를 사용하여 이 stage 를 구현한다.

#### Policy optimization objective

저자는 RL algorithm 으로 Generalized Advantage Estimation (GAE) 을 적용한 Proximal Policy Optimization (PPO) 을 채택한다. $\pi_\theta$ 를 현재 policy, $\pi_{\theta_{\text{old}}}$ 를 rollout batch 를 생성한 policy 라 하자. Clipped surrogate objective 는 다음과 같다.

$$
\mathcal{L}_{\text{actor}}(\theta)=-\mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t,\operatorname{clip}\left(r_t(\theta),1-\epsilon,1+\epsilon\right)\hat{A}_t\right)\right],
\tag{6}
$$

* $r_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{\theta_{\text{old}}}(a_t\mid s_t)$ 는 importance ratio 이다.
  * $s_t=(o_t,x,e)$ 는 현재 state (Sec. 2.3 에 따른 visual observation, task instruction 및 embodiment prompt) 이다.
  * $a_t$ 는 horizon $H$ 의 예측된 action chunk 이다.
* $\hat{A}_t$ 는 discount $\gamma=0.99$ 및 trace-decay $\lambda=0.95$ 를 갖는 GAE advantage estimate 이다.
* $\epsilon=0.2$ 는 대칭적으로 적용되는 clipping threshold 이다.

전체 loss 는 policy surrogate 와 value-function regression term 을 결합한다.

$$
\mathcal{L}(\theta)=\mathcal{L}_{\text{actor}}(\theta)+c_v\mathcal{L}_{\text{value}}(\theta),
\tag{7}
$$

여기서 $\mathcal{L}_{\text{value}}$ 는 value prediction 에 대한 loss 이고 $c_v=1$ 이다. 저자는 rollout batch 당 4 번의 optimization epoch 를 수행한다.

#### Value estimation

저자는 별도의 critic network 를 학습하는 대신 lightweight value head 를 vision-language backbone 에 직접 부착한다. Value head 는 모든 VLM hidden state 를 mean-pooling 하고 linear projection 을 통해 scalar value estimate 로 mapping 한다. Value-function gradient 가 pretrained backbone 을 통해 역전파되지 않도록 VLM hidden state 가 value head 에 입력되기 전에 stop-gradient 를 적용한다. Value head 는 clipped MSE loss 와 별도의 learning rate ($10^{-4}$, actor learning rate $5\times10^{-6}$ 의 약 20 배) 를 사용하여 학습되므로 policy update 를 보수적으로 유지하면서 빠르게 converge 할 수 있다.

#### Log-probability estimation under flow matching

저자의 flow-matching action decoder 에 PPO 를 적용할 때의 핵심 challenge 는 importance ratio $r_t(\theta)$ 에 필요한 log-probability $\log\pi_\theta(a_t\mid s_t)$ 를 계산하는 것이다. Softmax output 에서 log-probability 를 직접 얻을 수 있는 autoregressive token-based policy 와 달리, flow-matching model 은 학습된 velocity field 및 iterative denoising 을 통해 implicit density 를 정의한다. 저자는 각각의 Euler denoising step 에 controlled noise 를 주입하여 deterministic probability-flow ODE 를 이에 대응하는 SDE 로 변환한다. 이를 통해 각 transition 은 numerical ODE integration 없이 log-probability 를 analytically 계산할 수 있는 explicit Gaussian 이 된다.

Rollout 동안 intermediate denoising state 를 저장한다. PPO update 시에는 현재 parameters 하에서 velocity field 를 재평가하고 Gaussian log-probability 를 다시 계산하여 무시할 수 있을 정도로 작은 추가 cost 로 importance ratio 를 얻는다. 기본적으로 log-probability estimate 를 위해 rollout 당 하나의 denoising step 을 무작위로 선택하여 recomputation 동안 단 한 번의 추가 DiT forward pass 만을 필요로 한다. Log-probability 와 advantage 모두 action-chunk level 에서 계산된다. $H=16$ action step 으로 구성되는 각 chunk 는 하나의 scalar reward 와 하나의 advantage estimate 를 받으며, 이는 flow-matching decoder output 의 temporal granularity 와 일치한다.

#### Reward design

저자는 simulator 에서 얻은 sparse binary reward 를 사용한다. Episode 종료 시 task goal 이 달성되면 $R=1$, 그렇지 않으면 $R=0$ 이다. Action chunk 간 credit assignment 는 episode-level signal 을 value baseline 을 통해 역방향으로 전파하는 GAE (Eq. (6)) 로 처리한다. Learned reward model 은 사용하지 않으며, 모든 signal 은 simulator 의 ground-truth task-completion semantics 에서 얻는다.

#### Rollout infrastructure

On-policy rollout 은 downstream evaluation benchmark 를 반영하는 simulation environment 에서 수집된다. 저자는 remote benchmark server 가 simulation environment 를 hosting 하고 training process 가 network interface 를 통해 이와 통신하는 decoupled client-server architecture 를 채택한다. 이 분리를 통해 simulation workload 는 GPU-intensive policy optimization 과 독립적으로 scale up 할 수 있다. 저자는 task difficulty 에 비례하여 non-uniform allocation 을 적용한 여러 manipulation task suite 에 걸쳐 $N=128$ 개의 parallel environment instance 를 instantiate 한다.

각 training iteration 은 각각 128 environment step 으로 구성된 8 rollout epoch 를 수집하며, iteration 당 다음과 같은 transition chunk 를 얻는다 ($H=16$ 은 action chunk length 이다).

$$
N\times\lfloor128/H\rfloor\times8=128\times8\times8=8{,}192.
$$

Rollout 동안 action 은 temperature $\tau=1.0$ 으로 policy 에서 sampling 된다. Evaluation 시에는 action distribution 을 sharpen 하기 위해 temperature 를 $\tau=0.6$ 으로 줄인다. Rollout 동안 사용되는 embodiment prompt 는 SFT 에서의 prompt 와 동일하므로 RL stage 가 prompt conditioning 의 distribution shift 를 다시 도입하지 않도록 한다.

#### Out-of-domain generalization

Embodiment prompt 는 유일한 platform-specific interface 이기 때문에 RL-refined policy 는 추가 adaptation head 또는 domain-specific fine-tuning 없이 out-of-domain environment, task 및 embodiment 로 transfer 된다. Deployment 시 저자는 VLM backbone 과 DiT action decoder 를 변경하지 않은 채 embodiment prompt 를 arm configuration, control frequency 및 action space 를 포함하는 physical robot platform 의 textual description 으로 단순히 교체한다. 이러한 zero-shot generalization 은 저자의 training recipe 의 두 가지 특성에 의해 가능해진다.
* CPT stage 에서 model 은 이미 simulated 및 real-world visual distribution 모두에 노출되었으므로 (Sec. 3.1), backbone 의 visual representation 은 simulation renderer 에 특화되어 있지 않다.
* RL stage 는 visual domain 에 대해 invariant 한 task-success metric 을 optimize 하여 policy 가 renderer-specific texture 대신 semantically meaningful visual feature 에 의존하도록 장려한다.

저자는 Sec. 5.2.3 에서 각 post-training stage 의 누적 효과를 정량화한다.

# 5. Experiments

저자는 robotic manipulation 및 visual navigation 이라는 embodied AI 의 두 핵심 domain 을 포괄하면서 simulation 및 real-world setting 모두에서 Qwen-VLA 의 performance 를 평가하기 위해 광범위한 실험을 수행한다. 전체 평가에서 두 가지 model variant 를 평가한다.
* **Qwen-VLA-Base:** 다양한 embodied data 에 대한 large-scale pretraining 으로 학습한다.
* **Qwen-VLA-Instruct:** 다양한 simulated environment 및 task 에서 수집된 instruction-following data 로 추가 fine-tuning 하며, 하나의 unified model 로 더욱 높은 precision 및 reliability 를 갖는 fine-grained manipulation 과 navigation 을 실행할 수 있다.

## 5.1. Main Results

### 5.1.1. Manipulation Results in Simulation

Qwen-VLA 의 manipulation capability 를 포괄적으로 평가하기 위해 저자는 single-arm 및 dual-arm setting 을 포괄하는 4 가지 simulation environment, 즉 LIBERO, Simpler, RoboCasa-GR1 Tabletop Tasks 및 RoboTwin 2.0 에서 benchmark 를 수행한다.
* **LIBERO:** Libero-Spatial, Libero-Object, Libero-Goal 및 Libero-Long 의 4 가지 split 에 걸쳐 다양한 task 로 구성된 single-arm tabletop benchmark 이다.
* **Simpler-WidowX:** WidowX robot arm 을 사용하는 real-to-sim evaluation suite 이다.
* **RoboCasa-GR1:** 24 개 atomic kitchen task 를 갖는 bimanual humanoid benchmark 이다.
* **RoboTwin 2.0:** Easy 및 Hard difficulty tier 로 나뉘는 50 개 bimanual task 를 갖는 dual-arm benchmark 이다.

이러한 benchmark 는 tabletop pick-and-place 에서 long-horizon bimanual kitchen task 에 이르는 광범위한 manipulation skill 을 함께 시험한다. 모든 benchmark 에 대해 action chunk length 를 $H=16$ 으로 설정하고 StarVLA 의 standard evaluation protocol 에 따라 average success rate 를 보고한다.

![Table 4](images/image-123.png)

Tab. 4 는 저자의 generalist model 과 state-of-the-art specialist policy 를 비교한다. Specialist model 은 각 benchmark 에 대해 별도로 fine-tuning 되어 embodiment-specific 하게 유지되는 반면, 저자의 단일 generalist 는 여러 scene 및 embodiment 에 걸친 다양하고 large-scale 인 data 로 공동 학습되므로 embodiment-aware prompting 만으로 4 개 platform 모두에서 deployment 가 가능하다.

* **A single generalist outperforms most specialists.** All-in-one model 임에도 불구하고 Qwen-VLA-Instruct 는 대부분의 specialist baseline 을 능가한다.
  * LIBERO 에서 97.9% 를 달성하며 최상의 specialist 와 대등하다.
  * RoboCasa-GR1 에서 56.7% 에 도달하여 $\pi_{0.5}$ (37.0%), GR00T N1.6 (49.9%) 및 Being-H0.5 (53.3%) 를 능가한다.
  * Simpler-WidowX 에서 73.7% 를 달성하며 StarVLA-OFT (64.6%) 를 포함하는 specialist baseline 을 능가한다.
  * RoboTwin-Easy/Hard 에서 86.1%/87.2% 를 기록하여 이전의 최상위 specialist 인 ABot-M0 (86.0%/85.0%) 를 능가한다.
  * 이러한 결과는 joint multi-embodiment training 이 task-specific performance 를 희생하지 않음을 확인한다. 여러 benchmark 에서 generalist 는 전용 model 보다도 우수한 performance 를 보인다.
* **Pretraining provides a strong foundation, and instruction tuning yields substantial gains.** Qwen-VLA-Base 는 이미 준수한 performance (e.g., LIBERO 에서 90.8%, Simpler-WidowX 에서 64.3%) 를 달성하며, 이는 large-scale pretraining 이 embodiment 간에 transferable manipulation primitive 를 학습함을 나타낸다.
  * Instruction tuning 을 통해 Qwen-VLA-Instruct 는 모든 benchmark 에 걸쳐 일관되게 개선된다 (LIBERO 에서 +7.1%, RoboCasa-GR1 에서 +16.3%, Simpler-WidowX 에서 +9.4%, RoboTwin-Easy 에서 +21.8%, RoboTwin-Hard 에서 +20.8%).
  * 이는 적은 양의 task-specific alignment 로도 general pretrained representation 을 precise 하고 deployable 한 policy 로 변환하기에 충분함을 확인한다.

### 5.1.2. Manipulation Results in the Real World

저자는 대표적인 bimanual robot embodiment 인 ALOHA 에서 real-world dataset 을 수집한다. 이 platform 은 parallel-jaw gripper 를 장착한 두 개의 6-DoF robot arm 으로 구성되어 bimanual manipulation system 을 형성한다. 두 개의 wrist-mounted camera 및 하나의 first-person-view camera 를 포함한 3 개의 RGB camera 가 장착되어 있다. Simulated environment 에서 fine-tuning 된 Qwen-VLA-Instruct 와 달리, 저자는 여러 task 에 걸쳐 ALOHA 를 통해 수집된 demonstration 으로 fine-tuning 하여 real-world task 에서 Qwen-VLA 를 추가로 검증한다. Large-scale embodied pretraining 의 real-world setting 에 대한 transferability 를 평가하기 위해 동일한 architecture 를 공유하는 두 variant 를 준비한다.
* $\text{Qwen-VLA-aloha}_{\text{w/o pretrain}}$: scratch 부터 학습한다.
* $\text{Qwen-VLA-aloha}_{\text{w/ pretrain}}$: Qwen-VLA-Base 부터 fine-tuning 한다.

![Figure 4](images/image-124.png)

저자는 in-domain 및 out-of-distribution (OOD) scenario 를 모두 포괄하는 다양한 real-world manipulation task 에서 model 을 평가한다. In-domain evaluation 은 pick and place, table cleaning, bowl stacking, bowl picking and object placement, towel folding 및 fine-grained manipulation 의 6 가지 task category 를 포함한다. OOD evaluation 은 unseen color, instance, position, background 및 language instruction 에 대한 generalization 을 추가로 시험한다.

#### In-domain tasks

In-domain evaluation 은 complexity 가 증가하는 다음 6 가지 task category 를 포괄한다.
* **Task 1: Pick and Place.** Robot 은 block 및 pen 을 포함한 기본 object 를 집어 지정된 target location 에 배치한다.
* **Task 2: Table Cleaning.** Robot 은 table 위의 object 를 정리하여 target container 에 넣는다.
* **Task 3: Bowl Stacking.** Robot 은 language instruction 에서 지정한 color 순서대로 bowl 을 쌓는다.
* **Task 4: Bowl Pick & Place.** Robot 은 bowl 을 집어 올리고 language instruction 에 따라 target object 를 bowl 안에 배치한다.
* **Task 5: Towel Folding.** Robot 은 table 위의 towel 을 접으며 deformable object 에 대한 manipulation 능력을 시험한다.
* **Task 6: Fine-grained Manipulation.** 이 category 는 drawer 를 열어 object 를 안에 넣은 다음 닫기, object 를 slot 에 삽입하기 및 두 block 쌓기와 같은 여러 precise manipulation task 를 포함한다.

#### OOD tasks

OOD evaluation 은 서로 다른 유형의 generalization 을 평가하는 5 가지 setting 을 포함한다.
* **Color Generalization.** 이 setting 은 Task 1 및 Task 4 에서 color generalization 을 평가하며, robot 은 지정된 color (unseen) 의 bowl 을 집어 object 를 안에 넣거나 지정된 color (unseen) 의 pen 을 target container 에 넣는 것과 같은 unseen color specification 을 처리해야 한다.
* **Instance Generalization.** 이 setting 은 Task 1 및 Task 2 에서 instance generalization 을 평가하며, robot 은 table cleaning 동안 포도 (unseen) 및 레몬 (unseen), 또는 object placement 동안 빨간색 block (unseen) 과 같은 novel object 를 마주한다.
* **Position Generalization.** 이 setting 은 Task 3 및 Task 4 에서 position generalization 을 평가하며, bowl 및 target object 는 spatial configuration (unseen) 에 나타난다.
* **Background Generalization.** 이 setting 은 Task 2 및 Task 3 에서 background 및 lighting generalization 을 평가한다. Bowl stacking 을 위한 lighting condition (unseen) 과 table cleaning 을 위한 초록색 background (unseen) 를 포함한다.
* **Instruction Generalization.** 이 setting 은 Task 3 및 Task 6 에서 instruction generalization 을 평가하며, robot 은 주어진 language instruction 에 따라 서로 다른 action 을 실행해야 한다. 예시로는 지정된 순서 (unseen) 로 bowl 쌓기 또는 color relation 에 따라 block 쌓기, e.g., 초록색 block (unseen) 을 보라색 block (unseen) 위에 놓기 등이 있다.

#### Results on in-domain tasks

![Table 5](images/image-125.png)

Tab. 5 는 in-domain result 를 요약한다.
* $\text{Qwen-VLA-aloha}_{\text{w/ pretrain}}$ 은 83.6% 로 가장 높은 average success rate 를 달성하며, 대부분의 task category 에서 GR00T N1.6 및 $\pi_{0.5}$ 를 포함한 강력한 baseline 을 능가한다.
* Large-scale pretraining 의 이점은 $\text{Qwen-VLA-aloha}_{\text{w/o pretrain}}$ 과의 비교에서 명확하게 나타난다. Qwen-VLA-Base 부터 fine-tuning 하면 average success rate 가 48.5% 에서 83.6% 로 증가하며, 특히 Pick and Place, Table Cleaning, Bowl Stacking, Bowl Pick & Place 및 Fine-grained Manipulation 에서 큰 gain 이 나타난다.
* 이러한 결과는 pretraining 이 다양한 in-domain task 에 걸쳐 효과적으로 transfer 되는 real-world manipulation 의 강력한 foundation 을 제공함을 확인한다.

#### Results on OOD tasks

![Table 6](images/image-126.png)

Tab. 6 은 OOD generalization performance 를 보고한다.
* $\text{Qwen-VLA-aloha}_{\text{w/ pretrain}}$ 은 color, instance, position, background 및 instruction generalization 을 포함하는 모든 5 가지 generalization setting 에서 일관되게 최상의 result 를 달성한다.
* Average OOD success rate 는 76.9% 에 이르며, $\pi_{0.5}$ 보다 35.4 percentage point, $\text{Qwen-VLA-aloha}_{\text{w/o pretrain}}$ 보다 40.7 percentage point 만큼 크게 능가한다.
* Background 및 instruction generalization 에서 개선이 특히 크며, $\text{Qwen-VLA-aloha}_{\text{w/ pretrain}}$ 은 각각 80.8% 및 84.6% 를 달성한다.
* 이러한 결과는 pretraining 이 in-domain performance 를 개선할 뿐만 아니라 unseen visual condition, object instance, position 및 instruction variation 에 대해서도 더욱 강한 robustness 를 제공함을 시사한다.

#### Overall analysis

전반적으로 결과는 pretraining 이 real-world manipulation learning 에서 핵심 역할을 수행함을 입증한다. $\text{Qwen-VLA-aloha}_{\text{w/o pretrain}}$ 과 $\text{Qwen-VLA-aloha}_{\text{w/ pretrain}}$ 은 동일한 architecture 를 공유하지만, scratch 부터 training 하면 특히 OOD setting 하에서 훨씬 낮은 performance 로 이어진다. 이러한 비교는 performance gain 이 단순히 model architecture 에서 비롯되는 것이 아니라 주로 pretrained Qwen-VLA-Base model 에서 비롯됨을 나타낸다. 또한 $\text{Qwen-VLA-aloha}_{\text{w/ pretrain}}$ 의 강력한 OOD performance 는 pretrained vision-language-action representation 이 visual variation 과 instruction variation 모두에 걸친 generalization 을 효과적으로 지원할 수 있음을 보여준다.

### 5.1.3. Navigation Results

저자는 continuous environment 에서의 vision-and-language navigation (VLN-CE) 에서 Qwen-VLA 의 navigation capability 를 평가한다. 구체적으로 Qwen-VLA Base 및 Instruct version 을 R2R 및 RxR benchmark 의 Val-Unseen split 에서 시험하고 open-source baseline 과 비교한다. VLN-CE 의 default setting 을 사용하며, 특히 Qwen-VLA 의 predicted trajectory 와 호환되는 sliding-window waypoint action 을 구현한다.

![Table 7](images/image-127.png)

Tab. 7 에 나타나듯이 Qwen-VLA-Instruct 는 R2R 및 RxR benchmark 모두에 걸쳐 대부분의 metric 에서 최상의 performance 를 달성한다.
* R2R Val-Unseen 에서 가장 높은 Oracle Success rate (69.0) 및 Success Rate (57.5) 를 달성한다. StreamVLN 을 각각 4.8 및 0.6 point 만큼 능가하면서 경쟁력 있는 SPL 을 유지한다.
* 더욱 어려운 RxR Val-Unseen split 에서 Qwen-VLA-Instruct 는 SR (59.6) 및 SPL (47.8) 모두에서 앞서며 모든 baseline 을 상당한 차이로 능가한다.
* VLA 및 VLN data 에 대한 joint training 은 두 benchmark 모두에서 준수한 performance 를 유지한다.

### 5.1.4. Out-of-Distribution Evaluation on Static Manipulation

Pretraining prior 가 fine-tuning distribution 을 넘어 generalize 하는지 시험하기 위해 저자는 fine-tuning 이 단순한 pick-and-place 만을 포괄하지만 evaluation 에서는 unseen task type 을 요구하는 controlled OOD benchmark 를 구축한다. 저자는 WidowX robotic arm 을 사용하는 SimplerEnv framework 를 기반으로 3 개의 tabletop scene 에 걸친 6 개의 out-of-distribution task suite 인 SimplerEnv-OOD 를 개발한다. 모든 model 은 고정된 object pairing 을 갖는 단순한 pick-and-place demonstration 만을 포함하는 Bridge training split 에서만 fine-tuning 된다. OOD task instruction, spatial relation 또는 manipulation primitive 는 어느 것도 training data 에 나타나지 않는다. 6 가지 task 는 다음과 같다.
* **MoveAway:** 최종 거리가 초기 거리보다 커지도록 숟가락을 천에서 더 멀리 이동시킨다. 이는 거리를 증가시키는 placement 를 통해 positional generalization 을 시험한다.
* **MoveRight:** 숟가락을 천의 오른쪽으로 이동시킨다. 이는 직교 축 constraint 가 있는 directional placement 를 통해 positional generalization 을 시험한다.
* **PlaceNear:** 당근을 접시 위가 아니라 접시에 인접한 위치로 이동시킨다. 이는 proximity-based placement 를 통해 positional generalization 을 시험한다.
* **PlaceRight:** 숟가락을 천의 오른쪽 절반 영역에 배치한다. 이는 region-constrained placement 를 통해 positional generalization 을 시험하며, policy 가 sub-region specifier (“오른쪽 절반”) 를 해석하고 지정된 영역 내에서 올바른 target contact 와 spatial precision 을 모두 달성할 것을 요구한다.
* **PutFront:** 당근을 접시 앞에 놓는다. 이는 앞/뒤 directional axis 를 따른 positional generalization 을 시험한다.
* **StackYellow:** 노란색 block 을 집어 초록색 block 위에 쌓는다. Training data 는 초록색 block 을 노란색 block 위에 쌓는 경우만 포함한다. 이러한 역순은 color-based reasoning 및 training 동안 보지 못한 novel object-color binding 에 대한 generalization 을 요구하여 visual generalization 을 시험한다.

![Table 8](images/image-128.png)

Tab. 8 에 나타나듯이 Qwen-VLA-Instruct 는 32.0% 로 가장 높은 average success rate 를 달성하며, 대부분의 task 에서 $\pi_{0.5}$ (12.6%) 를 크게 능가한다.
* Positional generalization 에서 이점이 가장 크다. $\pi_{0.5}$ 는 MoveRight 와 PlaceNear 에서 완전히 실패하는 반면, Qwen-VLA-Instruct 는 각각 33.3% 및 39.6% 에 도달한다.
* MoveAway (43.8% vs. 26.1%) 및 PlaceRight (47.9% vs. 32.1%) 에서도 일관된 gain 이 나타나 unseen spatial instruction 에 대한 더 강한 generalization 을 나타낸다.
* Training data 는 초록색 block 을 노란색 block 위에 쌓는 경우만 포함하지만 task 는 역순을 요구하는 StackYellow (22.9% vs. 4.2%) 에서 Qwen-VLA-Instruct 는 novel color-object binding 에 대한 더욱 강한 generalization 을 보여준다.

### 5.1.5. Out-of-Distribution Evaluation on Dynamic Manipulation

복잡한 environment 에 robot 을 deployment 하려면 dynamic manipulation 을 숙달하고 독립적인 object motion 에 적응해야 한다. 이러한 핵심 capability 를 체계적으로 평가하기 위해 최근 도입된 DOMINO benchmark 는 포괄적인 evaluation paradigm 을 개척한다. 이는 예측할 수 없는 constraint 하에서 execution quality 를 포착하기 위한 hierarchical motion design 및 continuous Manipulation Score 를 혁신적으로 도입한다. 이러한 고유한 특성은 DOMINO 를 vision-language-action model 이 단순히 암기한 static routine 을 실행하는 것이 아니라 generalizable spatial-to-kinematic mapping capability 를 보유하는지 판단하는 뛰어난 stress test 로 만든다. 저자는 35 개의 모든 DOMINO suite 에 걸쳐 Qwen-VLA 를 zero-shot setting 에서 평가하고 Manipulation Score (MS) 와 함께 Success Rate (SR) 를 보고한다.

![Table 9](images/image-129.png)

Tab. 9 에 나타나듯이 Qwen-VLA 는 DOMINO benchmark 에서 전체적으로 최상의 performance 를 달성한다.
* Qwen-VLA-Instruct 는 가장 높은 SR (26.6%) 및 MS (39.5) 를 달성한다.
* Zero-shot category 에서 저자의 model 은 OpenVLA-OFT 와 $\pi_{0.5}$ 를 모두 SR 에서 19 percentage point 이상 능가함으로써 standard vision-language-action architecture 에 비해 상당한 이점을 보여준다.
* 또한 대표적인 WAM-style method 인 LingBot-VA 를 근소하게 능가하면서 moving-object dynamics 하에서 더욱 강한 continuous execution quality 를 보여준다.
* 중요하게도 Qwen-VLA 는 dynamic manipulation 에 대해 명시적으로 fine-tuning 된 전체 baseline suite 를 능가한다.
  * 예를 들어 advanced method 인 PUMA 는 dynamic awareness 를 유지하기 위해 DOMINO-specific fine-tuning 및 temporal motion input 에 의존한다.
  * 이러한 맞춤형 adaptation 없이 오직 current-frame observation 에만 의존함에도 불구하고 Qwen-VLA-Instruct 는 PUMA 를 SR 에서 9.4 percentage point, MS 에서 4.5 point 만큼 능가한다.
* 저자의 model 은 어떠한 dynamic-manipulation fine-tuning 없이 inference 시 current-frame observation 만 사용하여 이러한 인상적인 gain 을 달성한다. 이 결과는 transferable spatial-to-kinematic prior 를 학습하는 저자의 unified action-and-trajectory pretraining strategy 의 이점을 강조한다.

저자는 이러한 out-of-distribution generalization 이 decisive action generation 과 광범위한 embodied pretraining 의 결합에 기인한다고 본다.
* Flow-matching action decoder 는 coherent action chunk 를 생성한다. 이 mechanism 은 망설임을 줄이고 policy 가 좁은 temporal window 내에서 정확하게 action 을 수행하도록 돕는다.
* 추가로 manipulation, navigation, trajectory prediction 및 vision-language data 에 걸친 large-scale joint pretraining 은 visual grounding, spatial reasoning 및 continuous control 에 대한 transferable prior 를 제공한다. 이러한 robust prior 는 dynamic training data 가 전혀 없음에도 불구하고 Qwen-VLA 가 moving-object manipulation 으로 효과적으로 generalize 할 수 있게 한다.

### 5.1.6. Out-of-Distribution Generalization in Real World

![Figure 5](images/image-130.png)

Continual pretraining 을 정성적으로 조사하기 위해 저자는 ALOHA dual-arm robot 에서 color grounding, novel object manipulation, unseen object recognition 및 background robustness 의 4 가지 out-of-distribution setting 하에 Qwen-VLA-Base 를 평가한다. 대표적인 rollout 은 Fig. 5 에 제시된다.

* **Color grounding (top-left):** 저자는 Qwen-VLA-Base 가 오직 color 만 다른 시각적으로 유사한 object 를 구별할 수 있는지 시험한다.
  * 4 번의 trial 에 걸쳐 robot 은 각각 초록색, 파란색, 빨간색 및 노란색에 대해 “grasp {color} ball” 이라는 prompt 를 받는다.
  * 모든 경우에 model 은 target color 를 올바르게 식별하고 정확한 reaching-and-grasping trajectory 를 생성하여 continual pretraining 이후 color-conditioned semantic grounding 을 나타낸다.
* **Novel object grasping and compositional clean-up (top-right):** 다음으로 저자는 model 이 manipulation pretraining data 에서 한 번도 보지 못한 object 를 zero-shot 으로 grasp 할 수 있는지 시험한다.
  * 상단의 두 panel 은 manipulation training set 에 모두 존재하지 않는 초록색 브로콜리 및 장난감 오리에 대해 “grasp {object}” 로 prompting 한 grasping 을 보여준다.
  * Model 은 브로콜리를 성공적으로 localize 하고 grasp 한다. 장난감 오리의 경우 object 를 올바르게 식별하고 그 방향으로 접근하지만 불규칙한 shape 로 인해 안정적으로 grasp 하지 못한다.
  * 하단의 두 panel 은 “clean up the table” 로 prompting 된 compositional task 를 추가로 보여준다. Robot 은 파란색 우산, 장난감 오리 및 병에 담긴 요구르트를 순차적으로 집어 bin 에 넣는다. 세 가지 모두 manipulation set 에 존재하지 않는 일상 object 이다.
  * Qwen-VLA-Base 는 모든 object 를 순서대로 정리하여 novel object 에 대한 zero-shot visual recognition 및 각 pick-and-place cycle 이후의 re-planning 을 보여준다.
  * 이러한 behavior 는 혼합된 VL–VLA–VLN training setup 과 일치한다. Visual-language data 는 model 을 더 광범위한 object vocabulary 에 노출하며, in-domain demonstration 없이도 manipulation 으로 transfer 될 수 있다.
* **Unseen object interaction (bottom-left):** 저자는 pretraining 에서 완전히 부재한 object category 인 선글라스, 봉제 인형 및 장난감 오리에 대해 “approach {object}” instruction 을 제시하여 zero-shot generalization 을 추가로 조사한다.
  * 특히 “approach” action 자체는 저자의 manipulation data 에 거의 존재하지 않지만 model 은 instruction 을 올바르게 해석하고 각 target object 방향으로 end-effector 를 이동시킨다.
  * 장난감 오리의 경우 model 은 머리 부분을 grasp 하는 데도 성공한다.
  * 선글라스의 경우 model 은 object 를 정확하게 localize 하고 접근하지만, 얇고 평평한 geometry 로 인해 안정적으로 grasp 하지 못한다.
  * 이는 visual recognition 또는 instruction following 의 실패라기보다 shape generalization 의 물리적 한계를 반영한다.
  * 이 결과는 혼합 VL–VLA–VLN continual pretraining 에서 instruction-following transfer 가 이루어짐을 시사한다. Model 은 general-purpose pretraining data 의 linguistic 및 visual coverage 를 이용하여 novel action verb 를 따르고 unseen object 를 인식할 수 있다.
* **Background robustness (bottom-right):** 마지막으로 저자는 visual domain shift 에 대한 robustness 를 조사한다.
  * Qwen-VLA-Base 는 펜의 뚜껑을 성공적으로 열고 뚜껑을 table 에 놓는다. 이는 정확한 force control 을 필요로 하는 dexterous two-stage action 이다.
  * 이 task 는 pretraining 동안 경험했을 수 있으나, 여기서 사용한 노란색 background 는 training 동안 한 번도 보지 못했다. 이러한 unseen visual context 에도 불구하고 policy 는 어떠한 performance degradation 없이 task 를 완료한다.
  * Background perturbation 에 대한 이러한 invariance 는 continual pretraining 에 사용된 general-purpose VL understanding data 의 visual diversity 와 일치한다. 다양한 scene, lighting 및 background 를 갖는 natural image 에 대한 노출은 visual encoder 가 spurious background cue 보다 task-relevant object 에 집중하도록 장려할 수 있다.

## 5.2. Ablation Studies

### 5.2.1. Text-to-Action Pretraining Ablations

Sec. 3.1 에서 확립한 것처럼 T2A 는 오직 language 및 embodiment prompt 만으로 action distribution 을 복원하도록 decoder 를 학습하여 visual grounding 이 시작되기 전에 structured action prior 를 구축한다. 이제 저자는 이 prior 를 형성하는 5 가지 design choice, 즉 data composition, sequence prediction mode, visual input, flow-matching timestep distribution 및 training duration 에 대해 ablation 을 수행한다. 모든 ablation 은 동일한 downstream training recipe 를 공유하며, result 는 T2A checkpoint 로부터 SFT 를 수행한 이후 Simpler-WidowX 에서의 task-success rate (%) 이다.

![Figure 6](images/image-131.png)

#### Data composition

T2A 는 오직 language 로부터 action prior 를 습득하므로 data composition 은 decoder 가 학습하는 내용을 직접 형성한다. 저자는 두 가지 source 를 고려한다.
* **Syn (language-only synthetic trajectory from simulation pipeline):** 적은 cost 로 scale up 할 수 있고 task coverage 가 넓지만 trajectory 는 kinematically idealized 되어 있다.
* **Real (real-robot teleoperation data, vision dropped):** 실제 physical dynamics 를 포착하지만 collection cost 가 높고 task scope 가 더 좁다.

Fig. 6(a) 에 나타나듯이,
* 순수한 real T2A data 는 51.0% 를 달성하는 반면 순수한 synthetic data 는 64.1% 에 도달한다. 이는 더 나은 result 이지만 여전히 suboptimal 하다.
* 약 20% 의 synthetic data 와 80% 의 real data 를 혼합하면 최상의 result (71.1%) 를 달성하며, no-T2A baseline (60.9%) 에 비해 +10.2 percentage point (pp) 의 gain 을 얻는다.
* Syn 은 decoder 가 학습할 수 있는 language–action correspondence 의 coverage 를 확장하는 반면, Real 은 prior 를 물리적으로 타당한 dynamics 에 고정한다.

#### Sequence prediction mode: full-length vs. chunk

Full-sequence prediction 은 단일 forward pass 에서 전체 trajectory 를 supervise 하여 decoder 를 long-horizon temporal structure 및 자연스러운 시작/종료 pattern 에 노출한다. 반면 chunk prediction 은 각 trajectory 를 고정된 길이의 window 로 분할하고 task instruction 으로부터 다음 window 만 생성하도록 decoder 를 학습한다. 이는 long-horizon dependency 를 절단하고 chunk boundary 에서 positional ambiguity 를 발생시킨다.

Fig. 6(a) 는 full-sequence prediction 이 여러 data mixture 에 걸쳐 일관되게 chunk prediction 을 능가함을 보여준다.
* Synthetic data 가 10% 일 때 차이는 +4.9 pp (65.4% vs. 60.4%) 이며, synthetic data 가 0% (real-only) 일 때는 +2.9 pp (51.0% vs. 48.2%) 이다.
* Full trajectory 는 trajectory-level coherence 및 compositionality 를 포함하여 language 가 완전한 action sequence 로 mapping 되는 방식을 decoder 가 학습하도록 하는 반면, chunk 는 이러한 mapping 을 불완전하게 만드는 local fragment 만 제공한다.
* 중요하게도 action representation 은 T2A 및 downstream stage 사이에서 동일하다. Action 은 각 chunk 의 첫 번째 frame 에 대한 delta end-effector displacement 로 encode 되고 embodiment prompt 는 robot platform, normalization convention 및 prediction horizon 을 명시하여 decoder 가 동일한 T2A objective 내에서 이질적인 embodiment 를 처리할 수 있도록 한다.

#### Visual input during T2A

T2A 는 의도적으로 vision-free stage 로 설계된다. Image observation 을 포함하면 per-step cost 가 약 10 배 증가하며, 더욱 중요하게는 decoder 가 action 을 language 에 grounding 하는 방법을 학습하는 대신 visual cue 를 통해 shortcut 을 사용할 수 있게 된다.

Fig. 6(a) 는 이를 확인한다.
* Synthetic data 가 10% 일 때 image 를 사용하는 chunk prediction 은 57.6% 를 기록하며, image 가 없는 동일한 setting 은 60.4% 에 도달한다. Vision 을 포함하는 경우 -2.9 pp 의 penalty 가 발생한다.
* Image 가 존재할 때 decoder 는 신뢰할 수 있는 language–action mapping 을 구축하는 대신 visual correlation 에 의존할 수 있으며, 이는 T2A 가 구축하도록 설계된 바로 그 prior 를 약화한다.
* Image token 은 T2A 동안 완전히 제외되어야 한다. Visual grounding 은 CPT 로 연기되며, 그 시점에는 decoder 가 이미 잘 형성된 action prior 를 보유한다.

#### Flow-matching timestep distribution

Flow-matching policy 는 clean target ($\tau=0$) 과 pure noise ($\tau=1$) 사이를 interpolate 하는 scalar timestep $\tau\in[0,1]$ 에 conditioning 된다. Sampling distribution $p(\tau)$ 는 training 동안 어떤 noise level 이 가장 많은 gradient signal 을 받는지를 결정한다. 일반적인 방식은 clean end 쪽으로 density 를 집중시키는 Beta distribution 을 사용하는 것이며, 저자는 CPT 및 SFT stage 에서 이 convention 을 따른다. 그러나 T2A 는 visual conditioning 없이 작동하므로 decoder 는 denoising 을 guide 할 backbone feature 를 갖지 않는다. 저자는 language–action mapping 을 학습하기 위해 signal-to-noise ratio 가 가장 informative 한 intermediate timestep 으로 gradient 를 이동시키는 것이 더 효과적일 수 있다고 가정한다. 따라서 intermediate noise level 에서 peak 를 갖는 Sigmoid-Normal 과 Beta 를 비교한다 (Fig. 6(b)).

Fig. 6(b) 에 나타나듯이,
* T2A 에서 Sigmoid-Normal $p(\tau)$ 을 사용하고 SFT 에서 Beta $p(\tau)$ 을 사용하는 조합이 가장 높은 success rate (71.1%) 를 달성한다.
* T2A 를 Beta 로 교체하면 performance 가 65.4% (-5.7 pp) 로 감소하며, SFT 에서 Beta 대신 Sigmoid-Normal 을 사용하면 62.8% (-8.3 pp) 를 달성한다.
* 가장 나쁜 조합인 두 stage 모두에서 Beta 를 사용하는 경우 59.4% 에 불과하다.
* Denoising 을 guide 하는 visual conditioning 이 없으면 intermediate timestep 이 language–action prior 를 위한 가장 많은 learning signal 을 제공한다. CPT/SFT 에서 VLM backbone 이 풍부한 conditioning 을 제공하기 시작하면 gradient 를 더욱 균일하게 분산하는 Beta-shaped $p(\tau)$ 이 더욱 sample-efficient 해진다.

따라서 저자는 최종 pipeline 전반에 걸쳐 T2A 에서는 Sigmoid-Normal 을, CPT/SFT 에서는 Beta 를 사용한다.

#### T2A training duration

더 긴 T2A training 은 decoder 가 action distribution 을 더욱 충분히 탐색할 수 있도록 하지만, 고정된 T2A corpus 에 대한 과도한 training 은 corpus 의 특수한 특성에 overfit 하고 CPT 에서 활용할 수 있는 plasticity 를 감소시킬 위험이 있다. 저자는 최적의 지점을 찾기 위해 광범위한 T2A duration 에 대해 sweep 을 수행한다.

Fig. 6(c) 에 나타나듯이,
* Performance 는 2,000 step (71.1%) 에서 최고점에 도달하며 4,000 step (67.5%) 및 10,000 step (67.2%) 에서도 비교 가능한 수준을 유지한다.
* 40,000 step 에서는 60.4% 로 뚜렷한 degradation 을 관찰한다.
* 빠른 convergence 는 예상된 결과이다. T2A 가 학습하는 language–action mapping 은 구조적으로 전체 vision–language–action space 보다 저차원이므로 적은 수의 step 으로도 이를 포착하기에 충분하다. 장기간의 training 은 structural prior 를 개선하기보다 특정 trajectory instance 를 암기하기 시작한다.

저자는 유리한 cost–quality trade-off 를 제공하는 2,000 T2A step 을 최종 pipeline 의 default 로 채택한다.

### 5.2.2. Multi-Embodiment Co-training

저자는 multi-embodiment co-training 에 중요한 두 가지 design axis 를 연구한다. 즉, action learning 동안 vision-language data 의 역할 및 이질적인 action space 에 대한 projection policy 이다.

#### Impact of vision-language data on action learning

Vision-language supervision 은 discrete token space 에서 작동하는 반면 action prediction 은 continuous trajectory 를 대상으로 하지만, 두 objective 는 공통된 perceptual 및 linguistic backbone 을 공유한다. 자연스럽게 제기되는 질문은 embodied fine-tuning 동안 VL data 를 유지하는 것이 action quality 에 도움이 되는지 혹은 해가 되는지이다. 저자는 Fig. 7 에서 세 가지 configuration 을 비교한다 (원문은 아래 두 configuration 을 명시한다).
* **Action-only:** Backbone 은 VL supervision 없이 오직 embodied trajectory 로만 fine-tuning 된다.
* **Action + VL data:** 일정 비율의 VL data (VQA, captioning, spatial grounding) 를 training corpus 에 혼합한다.

![Figure 7](images/image-132.png)

Fig. 7(a) 에 나타나듯이 VL data 를 training 에 혼합하면 manipulation benchmark 에서 뚜렷한 이점을 얻는다.
* LIBERO 및 Simpler-WidowX 에서 VLA-Only 와 VL+VLA 는 거의 동일한 success rate 를 달성한다.
* 다양한 object 와 spatial configuration 을 갖는 복잡한 kitchen scene 에서 whole-body control 을 요구하는 RoboCasa-GR1 에서 VL+VLA 는 VLA-Only 에 비해 절대적으로 +4.9% (51.1% → 56.0%) 개선된다.

또한 저자는 pretrained DiT 를 새로운 Qwen3.5-4B VLM 에 부착하고 DiT 가 무작위로 initialize 되는 from-scratch baseline 과 비교한다. Fig. 7(b) 에 나타나듯이 pretrained DiT 는 training 전반에 걸쳐 from-scratch baseline 을 일관되게 능가하며 초기 stage 에서 더욱 빠르게 converge 하고 더 높은 peak success 를 달성한다.

#### Projection design for heterogeneous embodiments

서로 다른 robot platform 은 서로 다른 action dimensionality 와 semantics 를 갖는다 (e.g., 7-DoF arm vs. 29-DoF whole-body). 이질적인 action format 에 걸쳐 공유 representation space 를 학습하기 위해서는 DiT latent space 와 per-embodiment action vector 사이의 projection 이 이러한 불일치를 조정해야 한다. 이를 위해 저자는 대표적인 세 가지 design 을 비교한다.

* **Multi-MLP:** 각 embodiment 는 고유한 action dimension 을 DiT hidden size 로 mapping 하는 private encoder MLP 및 이를 역으로 mapping 하는 private decoder MLP 를 보유한다.
  * $d_i$ 를 embodiment $i$ 의 action dimensionality, $h$ 를 DiT hidden size, $N$ 을 embodiment 수라고 하자.
  * 각 embodiment 는 private encoder $f_i^{\text{enc}}:\mathbb{R}^{d_i}\rightarrow\mathbb{R}^{h}$ 와 decoder $f_i^{\text{dec}}:\mathbb{R}^{h}\rightarrow\mathbb{R}^{d_i}$ 를 보유하며, 총 parameter 수는 $2h\sum_{i=1}^{N}d_i$ 이다.
* **Concatenation:** 모든 $N$ 개 embodiment 의 action 을 dimensionality $D=\sum_{i=1}^{N}d_i$ 인 하나의 vector 로 concatenate 하며, 각 embodiment 는 전용의 서로 겹치지 않는 segment 를 차지한다.
  * Shared encoder $f^{\text{enc}}:\mathbb{R}^{D}\rightarrow\mathbb{R}^{h}$ 와 decoder $f^{\text{dec}}:\mathbb{R}^{h}\rightarrow\mathbb{R}^{D}$ 가 전체 vector 를 처리한다 ($2h\sum_{i=1}^{N}d_i$ parameters).
  * 각 embodiment 는 대응하는 segment 에서 prediction 을 가져온다.
* **Zero-Padding:** 단일 shared MLP 가 모든 embodiment 를 encode 하며, 더 짧은 action vector 는 encoding 전에 $d_{\max}=\max_i d_i$ 까지 오른쪽을 0 으로 padding 한다.
  * Shared encoder $f^{\text{enc}}:\mathbb{R}^{d_{\max}}\rightarrow\mathbb{R}^{h}$ 와 decoder $f^{\text{dec}}:\mathbb{R}^{h}\rightarrow\mathbb{R}^{d_{\max}}$ 가 padded vector 를 처리하며 ($2hd_{\max}$ parameters), 각 embodiment 는 자신의 $d_i$-dimensional prefix 만 읽는다.
  * $d_{\max}\le\sum_i d_i$ 이므로 Zero-Padding 은 Multi-MLP 및 Concatenation 보다 더 적은 projection parameters 를 사용한다.

![Table 10](images/image-133.png)

Tab. 10 에 나타나듯이,
* 모든 co-training projection design 은 두 benchmark 에서 single-embodiment baseline 과 비슷한 performance 를 달성한다 (Bridge single-train 62.8% vs. co-train 약 63%, RoboCasa single-train 53.4% vs. co-train 52–53%). 이는 multi-embodiment co-training 이 각 dataset 에서 독립적으로 training 하는 것에 비해 유의미한 penalty 를 도입하지 않음을 확인한다.
* 세 가지 design 사이의 performance 차이는 미미하며 (두 benchmark 모두 절대적으로 1.2% 미만), 이는 shared latent space 가 확립되면 projection architecture 의 선택이 task success 에 제한적인 영향을 미침을 나타낸다.
* 그러나 Zero-Padding 은 architecture 측면에서 가장 가볍다. Multi-MLP 및 Concatenation 의 $2h\sum_i d_i$ 와 비교하여 단지 $2hd_{\max}$ 개의 projection parameters 만 필요로 한다.

따라서 저자는 Zero-Padding 을 default projection design 으로 채택한다.

### 5.2.3. Effect of RL Post-Training

저자는 SFT 에 더해 RL 이 추가적인 gain 을 제공하는지, 그리고 이러한 gain 이 RL training 동안 보지 못한 benchmark 로 transfer 되는지를 연구한다. 각 post-training stage 의 contribution 을 분리하기 위해 training pipeline 을 따라 다음의 세 checkpoint 를 평가한다.
* CPT base model (Qwen-VLA-Base)
* Multi-task SFT 이후의 model (+SFT)
* RL refinement 이후의 model (+RL, i.e., Qwen-VLA-Instruct)

RL rollout 은 sparse binary success reward 를 사용하여 SimplerEnv 에서만 수집된다. RL stage 동안 다른 benchmark data 는 사용하지 않는다.

![Table 11](images/image-134.png)

Tab. 11 에 나타나듯이 각 post-training stage 는 상호 보완적인 gain 을 제공한다.
* SFT 는 general-purpose CPT representation 을 downstream task distribution 에 특화함으로써 모든 benchmark 에 걸쳐 큰 개선을 제공한다.
* 이후 RL 은 SFT 에 추가적인 개선을 제공하며 RL rollout 이 수집되는 environment 인 SimplerEnv 에서 가장 큰 gain (+2.9 pp, 70.8% 에서 73.7% 로 증가) 을 보인다.
* 이는 closed-loop task success 를 직접 optimize 하는 것이 imitation objective 만으로는 얻을 수 없는 policy improvement 를 포착함을 확인한다.

더욱 중요하게도 RL gain 은 training environment 에 국한되지 않는다.
* RL rollout distribution 에 포함되지 않은 benchmark 에서는 performance 가 유지되거나 소폭 개선된다. RoboCasa 는 0.7 pp, RoboTwin-Hard 는 0.1 pp, LIBERO 는 0.1 pp, SimplerEnv-OOD 에 대한 OOD evaluation 은 0.4 pp 증가한다.
* RoboTwin-Easy 는 무시할 수 있는 변화 (0.6 pp 미만) 를 보이며, 이는 RL 이 held-out task 에서 catastrophic forgetting 을 일으키지 않음을 확인한다.
* Moving object 에 대한 zero-shot generalization 을 시험하는 DOMINO dynamic manipulation benchmark 에서는 RL training 동안 dynamic manipulation data 가 전혀 없었음에도 SR (25.7% → 26.6%) 과 MS (39.1 → 39.5) 모두 개선된다.
* 이러한 결과는 simulation 에서 task-success optimization 이 약간의 positive transfer 와 함께 performance 를 유지함을 나타낸다. Policy 는 더욱 단호하게 action 을 실행하고 누적되는 error 에서 recover 하는 방법을 학습하며, 이러한 이점은 evaluation setting 전반에 걸쳐 generalize 된다.

### 5.2.4. State Conditioning

많은 robot learning method 는 현재 robot configuration 을 아는 것이 다음 action 을 예측하는 데 도움이 된다는 가정 하에 visual observation 뿐만 아니라 explicit proprioceptive state (e.g., joint angle) 에도 policy 를 conditioning 한다. 그러나 서로 다른 platform 은 서로 다른 joint space 와 kinematic structure 를 갖기 때문에 proprioceptive input 은 cross-embodiment generalization 을 저해할 수 있는 embodiment-specific dependency 를 도입하기도 한다. 저자는 explicit state conditioning 이 Qwen-VLA 의 action learning 에 이점을 제공하는지, 그렇다면 architecture 의 어느 부분에 state 를 주입해야 하는지를 조사한다. RoboTwin-2.0 에서 다음 세 가지 strategy 를 비교한다.
* **No State:** Model 은 visual observation 및 language instruction 만을 입력받는다. VLM backbone 과 DiT action decoder 어느 쪽에도 proprioceptive information 은 제공되지 않는다.
* **State in VLM Prompt:** Joint angle 은 dimension 당 256 개 bin 으로 discretize 되고 language prompt 로 serialize 된다. e.g., `state: [34, 128, 67, 200, 55, 12, 88] pick up the bowl`. VLM 은 image 및 instruction 과 함께 state token 을 처리하며, DiT 는 추가적인 state input 을 받지 않는다.
* **State in DiT:** Joint angle 은 continuous-valued vector 로서 VLM 을 완전히 우회하여 추가 conditioning input 으로 DiT action decoder 에 직접 전달된다.

![Table 12](images/image-135.png)

Tab. 12 에 나타나듯이,
* Proprioceptive state 를 포함하는 것은 injection strategy 에 무관하게 미미한 gain 만을 제공한다. Vision-only baseline 에 비해 Easy 에서 최대 +0.7 pp, Hard 에서 최대 +1.3 pp 이다.
* 두 injection strategy 는 비슷한 performance 를 보이며 (0.4 pp 이하의 차이), 이는 VLM 의 semantic processing 과 DiT 의 continuous conditioning 어느 쪽도 joint-angle information 을 encode 하는 데 명확한 이점을 제공하지 않음을 시사한다.

저자는 state conditioning 의 제한적인 영향이 두 가지 요인에 기인한다고 본다.
* 첫째, multi-view visual observation 은 이미 robot 의 현재 configuration 에 대한 sufficient information 을 제공하며, 특히 end-effector 가 하나 이상의 camera view 에서 보이는 task 에서 그러하다.
* 둘째, flow-matching action decoder 는 absolute pose 가 아닌 relative action displacement 를 예측하므로 explicit current-state reference 에 대한 필요성을 줄인다.

제한적인 이점과 다양한 platform 에 걸쳐 embodiment-specific state interface 를 유지하는 데 수반되는 추가 complexity 를 고려하여 저자는 default framework 에 state conditioning 을 포함하지 않기로 결정하고 embodiment-aware text prompt 를 유일한 platform-specific input 으로 유지한다.

# 6. Conclusion

저자는 Qwen vision-language backbone 을 perception 및 reasoning 에서 embodied action generation 으로 확장하는 unified vision-language-action model 인 Qwen-VLA 를 제시했다. Manipulation, navigation, egocentric action modeling 및 trajectory prediction 을 공유 action-and-trajectory prediction framework 내에서 정식화함으로써 Qwen-VLA 는 단일 model 이 task, environment 및 robot embodiment 에 걸친 이질적인 embodied data 로부터 학습할 수 있도록 한다. Embodiment-aware prompt conditioning, DiT-based flow-matching action decoder, large-scale joint pretraining 및 SFT/RL post-training 을 통해 Qwen-VLA 는 서로 다른 control convention 에 걸쳐 flexibility 를 유지하면서 강력한 generalist performance 를 달성한다.

저자의 결과는 language-grounded VLA model 이 multimodal perception, instruction understanding, embodiment constraint 및 executable action 을 align 함으로써 embodied intelligence 를 향한 실용적인 경로를 제공한다는 것을 시사한다. Visual prediction-centric world model 과 비교하여 Qwen-VLA 는 multimodal understanding 을 embodied agent 에 의해 실행될 수 있는 action 에 grounding 하는 것을 강조한다. 종합적으로 이러한 결과는 VLA model 이 multimodal foundation model 과 embodied agent 사이의 actionable interface 로 기능하여 high-level language reasoning 과 low-level physical control 을 연결할 수 있음을 나타낸다.

# 7. Limitations and Future Work

Generalist capability 에도 불구하고 Qwen-VLA 는 여전히 여러 가지 limitation 을 갖는다.
* 첫째, embodied action data 는 vision-language pretraining data 보다 여전히 훨씬 작고 다양성이 부족하며, 이는 long-tail object, environment, embodiment 및 contact-rich interaction 에 대한 robustness 를 제한한다.
* 둘째, vision-language understanding, navigation 및 action generation 에 걸친 joint training 은 optimization trade-off 를 도입한다. Action-oriented training 은 policy learning 을 개선하지만 일부 순수 vision-language 및 navigation evaluation 의 performance 를 다소 저하시킬 수 있으며, 이는 더 나은 objective balancing, data curricula 및 modular specialization 의 필요성을 시사한다.
* 셋째, 현재 evaluation 은 여전히 대부분 short-horizon 이고 benchmark-driven 이므로 장시간에 걸쳐 실패가 발생하기 쉬운 real-world deployment 는 해결되지 않은 challenge 로 남는다.

이러한 limitation 은 다음과 같은 여러 future direction 의 동기가 된다.
* Autonomous collection, simulation 및 sim-to-real transfer 를 통해 real-world interaction data 를 scale up 하는 것은 robustness 를 개선하는 데 중요할 것이다.
* Egocentric 및 third-person view 모두에서의 large-scale human video 는 robot demonstration 을 넘어서는 physical prior 및 temporal abstraction 을 제공할 수 있다.
* 미래 model 은 long-horizon planning, episodic memory 및 world modeling 을 포함하여 agent 가 state 를 추적하고 task 를 분해하고 failure 에서 recover 하며 action consequence 를 예측할 수 있도록 해야 한다.
* 마지막으로 force, tactile 및 proprioceptive signal 과 같은 더욱 풍부한 physical feedback 을 simulation 및 real world 에서의 large-scale reinforcement learning 과 결합하면 language-grounded embodied understanding 과 신뢰할 수 있는 control 사이의 gap 을 더욱 좁힐 수 있다.
