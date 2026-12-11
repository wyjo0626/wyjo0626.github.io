---
slug: LingBot-VLA
title: "A Pragmatic VLA Foundation Model"
tags: [VLA, Foundation, LingBot, Pragmatic VLA]
---

논문 및 이미지 출처 : <https://arxiv.org/pdf/2601.18692>

# Abstract

robotic manipulation 에서 큰 잠재력을 제공하는 유능한 Vision-Language-Action (VLA) foundation model 은 cost efficiency (e.g., adaptation 에 필요한 data 및 GPU hours) 를 보장하면서 다양한 task 와 platform 에 걸쳐 충실하게 generalize 할 수 있어야 한다. 이를 위해 저자는 널리 사용되는 9 개의 dual-arm robot configuration 에서 수집한 약 20,000 시간의 real-world data 로 LingBot-VLA 를 개발한다. 각 task 에 대해 130 개의 post-training episode 를 사용하여 각각 100 개의 task 를 수행하는 4 개의 robotic platform 에서 체계적인 평가를 수행한 결과, 저자의 model 은 경쟁 model 보다 명확하게 우수한 성능을 달성하며 강력한 performance 와 폭넓은 generalizability 를 보여준다. 또한 저자는 8-GPU training setup 에서 초당 261 samples 의 throughput 을 제공하는 효율적인 codebase 를 구축하였으며, 이는 기존 VLA-oriented codebase 대비 (사용하는 VLM base model 에 따라) $1.5\sim2.8\times$ 의 speedup 에 해당한다. 이러한 특징은 저자의 model 이 real-world deployment 에 적합하도록 보장한다. robot learning 분야의 발전을 위해 저자는 더욱 도전적인 task 를 가능하게 하고 타당한 evaluation standard 를 촉진하는 데 중점을 두어 code, base model 및 benchmark data 를 공개한다.

* Website: https://technology.robbyant.com/lingbot-vla
* Github: https://github.com/robbyant/lingbot-vla
* Checkpoints: https://huggingface.co/collections/robbyant/lingbot-vla

# 1. Introduction

Vision-Language-Action (VLA) foundation model 은 robot 이 natural language instruction 에 따라 다양한 manipulation task 를 수행하도록 하는 유망한 방법으로 등장하였다. large-scale pre-training 을 통해 이러한 model 은 다양한 task 와 robotic platform 에 빠르게 adapt 할 수 있는 generalizable skill 을 획득한다. 상당한 진전에도 불구하고, 점차 방대해지는 pre-training dataset 에 따라 real-robot performance 가 어떻게 scale 하는지에 대한 포괄적인 empirical study 는 여전히 부족하다. 또한 community 에는 방대한 양의 data 에 대해 이러한 scaling evaluation 을 효율적으로 수행할 수 있는 고도로 최적화된 training codebase 가 부족하다. 따라서 real-world setting 에서 조사해야 하는 근본적인 질문은 다음과 같다. VLA model 은 방대한 real-world robot data 에 따라 실제로 어떻게 scale 하는가?

VLA model 의 scaling behavior 를 이해하는 것은 robot learning, 특히 방대하고 다양한 real-world dataset 에서 매우 중요하다. 본 연구에서 저자는 VLA pre-training 동안 data volume 및 diversity 에 따라 success rate 가 어떻게 scale 하는지 체계적으로 실증 조사한다. pre-training data 를 3,000 시간에서 20,000 시간으로 scale 함으로써 downstream success rate 가 일관되고 상당하게 향상됨을 보여준다. 특히 이러한 scaling behavior 는 20,000 시간에 도달해도 saturation 의 징후를 보이지 않으며, 이는 VLA performance 가 증가한 data volume 으로부터 계속 이점을 얻는다는 것을 시사한다. 이러한 결과는 real-world robot learning 에서 유리한 scaling property 에 대한 최초의 empirical evidence 를 제공하며, 향후 VLA 개발 및 large-scale data curation 에 중요한 통찰을 제공한다.

scaling analysis 가 유리한 performance trend 를 보여주지만, 이러한 통찰을 신뢰할 수 있고 deployment 가능한 system 으로 전환하려면 실제 robotic platform 에서 large-scale 의 엄격한 평가가 필요하다. 신중하게 설계된 100 개의 task 를 제공하는 GM-100 덕분에 저자는 embodiment 별로 각 task 에 대해 130 개의 episode 를 사용하여 4 개의 robotic platform 에 걸쳐 체계적인 평가를 수행한다. task diversity 와 multi-platform consistency 를 강조함으로써 저자의 evaluation framework 는 타당한 VLA benchmarking 을 위한 새로운 standard 의 선택지를 제공한다.

![Figure 1](images/image-109.png)

본 논문에서 저자는 9 개의 robotic platform 에서 수집한 약 20,000 시간의 real-world manipulation data 로 학습한 실용적인 VLA foundation model 인 LingBot-VLA 를 제시한다. 포괄적인 benchmark 에 대한 체계적인 평가는 LingBot-VLA 가 기존 방법과 비교하여 state-of-the-art performance 및 뛰어난 generalization 을 달성함을 보여준다. model capability 외에도 저자는 large-scale robot learning 에 높은 computational efficiency 가 필요함을 강조한다. 이를 위해 저자는 8-GPU cluster 에서 초당 261 samples 의 throughput 을 달성하는 최적화된 codebase 를 개발하였다. 이러한 efficiency 향상은 training cycle 을 상당히 단축하고 computational overhead 를 줄여 전체 cost 를 낮춘다. 우수한 performance, 폭넓은 generalizability 및 computational efficiency 를 결합함으로써 LingBot-VLA 는 real-world robotic application 에 적합하다. community 의 발전을 촉진하기 위해 저자는 더욱 도전적인 task 를 가능하게 하고 타당한 evaluation standard 를 촉진하는 데 중점을 두어 code, base model 및 benchmark data 를 공개한다.

# 2. Related Work

## 2.1 Vision-Language-Action Models

#### Foundation VLA

Vision-Language-Action foundation model 은 일반적으로 강력한 pre-trained Vision-Language Model (VLM) 을 semantic backbone 으로 채택하고 diffusion-based action head 와 결합한다. 최근 VLA foundation model 은 더 큰 규모와 점차 다양해지는 dataset 에서 pre-training 을 수행한 후 향상된 multi-task execution capability 와 우수한 multi-embodiment adaptability 를 보여주었다. 이전 VLA foundation model 에 사용된 dataset 과 달리 저자의 model 은 약 20,000 시간에 달하는 방대한 multi-embodiment data corpus 에서 pre-train 된다. 높은 behavioral diversity 를 특징으로 하는 이 massive-scale dataset 은 다양한 robotic manipulation task 에 걸쳐 model 의 generalization capability 를 크게 강화한다.

#### Spatial VLA

기존 VLA model 은 semantic understanding 에 뛰어나지만, 복잡한 spatial manipulation 에 필요한 정밀한 geometric reasoning 과 depth perception 에 어려움을 겪는 경우가 많다. 이를 해결하기 위해 여러 연구에서 spatial representation 을 VLA framework 에 통합하였다.

* 여러 연구는 downstream task 에서 VLA 의 spatial manipulation capability 를 향상하기 위해 embodied scenario 에서 VLM 의 spatial awareness 를 강화하는 데 중점을 두었다.
* 다른 연구들은 VLA training 단계에서 depth information 을 explicit 또는 implicit 하게 통합한다.
* Spatial Forcing 은 VLA visual embedding 과 spatial representation 의 통합을 강제하는 간결한 alignment strategy 를 사용하여 model 의 spatial comprehension 을 상당히 향상한다.

## 2.2 Evaluation on Robot Policy

현재 robot policy 에 대한 evaluation methodology 는 주로 simulation-based evaluation 과 real-world embodiment-based evaluation 의 두 범주로 나뉜다.

* simulation-based benchmark 는 policy 의 capability 를 빠르고 편리하게 평가하는 수단을 제공하며, 매우 낮은 cost 로 방대하고 다양한 interaction scenario 에 걸쳐 large-scale parallel testing 을 가능하게 한다. simulation environment 는 일반적으로 이상화된 physical model 을 사용하므로 그 결과가 실제 물리적 세계의 복잡성을 완전히 반영하지 못하는 경우가 많다.
* 반면 real-world evaluation 의 efficiency 는 광범위한 hardware parallelism 의 필요성으로 인해 병목이 발생하는 경우가 많다. 그 결과 대부분의 기존 VLA 연구는 소수의 task 에서 제한된 수의 방법을 비교하는 데 그쳤다.

policy 의 real-world performance 를 더욱 포괄적으로 평가하기 위해 본 연구에서는 서로 다른 3 개의 robotic platform 에서 각 platform 별로 100 개의 task 를 수행하는 평가를 진행한다. 또한 저자는 주요 VLA model 이 real-world scenario 에서 마주하는 diversity 에 어떻게 adapt 하는지 철저하게 분석한다.

## 2.3 Efficient VLA Training

VLA model 의 빠른 발전은 특화된 training infrastructure 의 개발을 촉진하였다. 최근 community 에서는 서로 다른 연구 우선순위를 충족하는 여러 잘 설계된 open-source codebase 가 등장하였다.

* 예를 들어 OpenPI repository 는 $\pi$ series model 의 training 을 위해 JAX 와 PyTorch 를 모두 지원하는 다목적 framework 를 제공한다.
* StarVLA 는 VLA 와 VLM 의 co-training 에 특화되어 최적화된 modular 하고 사용하기 쉬운 codebase 를 도입하여 semantic knowledge 를 robotic control 로 transfer 하는 것을 촉진한다.
* 또한 Dexbotic 은 data ingestion 부터 model deployment 까지의 pipeline 을 표준화하는 데 중점을 두어 VLA 의 개발 lifecycle 을 간소화하는 통합적이고 효율적인 solution 으로 설계되었다.

이러한 발전에도 불구하고 data I/O bottleneck 및 communication overhead 로 인해 multi-node cluster 에서 large-scale VLA model 을 training 하는 것은 여전히 상당한 도전 과제이다. 이러한 격차를 해소하기 위해 저자는 large-scale VLA training 을 위해 설계된 high-performance open-source codebase 인 LingBot-VLA 를 제시한다. 기존 framework 와 달리 저자의 codebase 는 data loading, distributed training strategy 및 operator-level acceleration 에서 체계적인 최적화를 구현한다. 이러한 개선은 training throughput 과 scalability 의 전반적인 향상으로 이어지며, community 가 robotic foundation model 의 scaling 한계를 탐구할 수 있는 더욱 효율적인 기반을 제공한다.

# 3. Pre-training Dataset

## 3.1 Data Collection

pre-training dataset 은 Fig. 2 에 제시된 바와 같이 널리 사용되는 9 개의 dual-arm robot embodiment 에서 수집한 large-scale teleoperated data 를 기반으로 구축된다. 저자는 이러한 embodiment 를 아래에서 설명한다.

![Figure 2](images/image-110.png)

* **AgiBot G1:** 이 setup 은 2 개의 7-DoF arm 및 3 개의 RGB-D camera 를 갖추고 있다. 이 setup 에서 robot data 는 VR-based teleoperation 을 통해 수집된다.
* **AgileX:** 이 setup 은 3 개의 camera 및 2 개의 6-DoF arm 을 갖추고 있다. data collection 과정에서 isomorphic arm 을 사용하여 robot control 을 수행한다.
* **Galaxea R1Lite:** 이 setup 은 2 개의 6-DoF arm, 1 개의 stereo camera 및 2 개의 wrist camera 를 갖추고 있다.
* **Galaxea R1Pro:** 이 setup 에서는 2 개의 7-DoF arm, 1 개의 stereo camera 및 2 개의 wrist camera 가 사용된다.
* **Realman Rs-02:** 이 setup 은 3 개의 camera 를 사용하며, 2 개의 7-DoF arm 과 2 개의 parallel gripper 로 구성된 16-dimensional configuration 및 action space 를 특징으로 한다.
* **Leju KUAVO 4 Pro:** 2 개의 7-DoF arm, 2 개의 parallel gripper, 1 개의 head-mounted camera 및 2 개의 wrist-mounted camera 를 갖춘 bipedal humanoid robot 이다.
* **Qinglong:** 2 개의 7-DoF arm 과 3 개의 camera (head 에 1 개 및 각 wrist 에 1 개씩) 를 갖춘 humanoid robot 이다.
* **ARX Lift2:** 이 setup 은 3 개의 camera 및 2 개의 6-DoF arm 을 사용한다.
* **Bimanual Franka:** 이 setup 은 2 개의 7-DoF arm 과 2 개의 parallel gripper 를 사용하여 16-dimensional action space 를 형성하며, 3 개의 camera 를 갖추고 있다.

## 3.2 Data Labeling

정확한 language instruction 을 얻기 위해 저자는 다음과 같은 annotation 을 수행한다.

* **(1) Video Segment:** robot 에 의해 촬영된 여러 viewpoint 의 video 를 human annotator 가 사전에 정의된 atomic action 에 따라 함께 clip 으로 분할한다. 또한 video 내 redundant information 을 줄이기 위해 video 의 시작과 끝에 있는 static frame 을 이 단계에서 제거한다.
* **(2) Instruction Annotation:** robot 의 전체 motion trajectory 를 포함하는 video 와 각 atomic action 에 대한 video clip 을 획득한 후, 저자는 Fig. 1 에 제시된 바와 같이 task 및 sub-task instruction 을 정확하게 annotation 하기 위해 Qwen3-VL-235B-A22B 를 사용한다.

# 4. Model Training

## 4.1 Architecture

잘 학습된 vision-language representation 을 활용하기 위해 LingBot-VLA 는 pre-trained VLM (i.e., Qwen2.5-VL) 과 'action expert' 라고 불리는 initialize 된 action generation module 을 통합한다. 이러한 component 는 BAGEL 과 같은 Mixture-of-Transformers (MoT) architecture 를 통해 구성되며, 여기서 vision-language 및 action modality 는 서로 다른 transformer pathway 를 통해 처리되고, layer-wise unified sequence modeling 을 위한 shared self-attention mechanism 으로 결합된다. 이러한 MoT framework 는 VLM 의 high-dimensional semantic prior 가 모든 layer 에 걸쳐 지속적으로 guidance 를 제공하도록 보장하는 동시에 modality-specific processing 을 유지하여 cross-modal interference 를 완화한다. LingBot-VLA 의 architecture 는 Fig. 1 에 제시되어 있다.

multi-view operational image 와 관련 task instruction 은 이후의 action generation 을 위한 multimodal conditioning 을 확립하기 위해 VLM 을 통해 일관된 방식으로 encode 된다. 동시에 robot 의 proprioceptive sequence, 구체적으로 initial state 와 action chunk 는 action generation 을 예측하기 위해 action expert 에 입력된다. 저자는 continuous action modeling 을 위해 Flow Matching 을 사용하며, 이는 유연하고 부드러운 robotic control 을 가능하게 하여 복잡한 task 와 다양한 robot 에 걸쳐 높은 정밀도의 execution 을 보장한다.

LingBot-VLA 에서 VLM 과 action expert 는 shared self-attention mechanism 을 통해 상호작용하며, unified layer-wise representation 을 가능하게 한다. 따라서 timestamp $t$ 에서의 joint modeling sequence 는 observation condition $O_t$ 와 action chunk $A_t$ 의 concatenation 으로 정식화된다. 구체적으로 observation context 는 다음과 같이 정의된다.

$$
O_t = [I_t^1, I_t^2, I_t^3, T_t, s_t] \tag{1}
$$

* $I_t^{1,2,3}$ 는 dual-arm robot 의 3-view operational image 이다.
* $T_t$ 는 task instruction 이다.
* $s_t$ 는 robot state 이다.

$O_t$ 는 이러한 요소들의 token 을 포함한다. 이에 대응하는 action sequence 는 다음과 같이 나타낸다.

$$
A_t = [a_t, a_{t+1}, \ldots, a_{t+T-1}] \tag{2}
$$

여기서 $T$ 는 action chunk length, i.e., 예측된 trajectory 의 temporal horizon 을 나타내며 저자의 pre-training 단계에서는 50 으로 설정된다. 따라서 training objective 는 conditional flow matching 을 통해 conditional distribution $p(A_t\mid O_t)$ 를 모델링하는 것이다. flow timestep $s\in[0,1]$ 에 대해 저자는 Gaussian noise $\epsilon\sim\mathcal{N}(0,I)$ 와 ground-truth action $A_t$ 사이의 linear interpolation 을 통해 probability path 를 정의하여 intermediate action $A_{t,s}=sA_t+(1-s)\epsilon$ 을 얻는다. $A_{t,s}$ 의 conditional distribution 은 다음과 같이 정식화된다.

$$
p(A_{t,s}\mid A_t)=\mathcal{N}(sA_t,(1-s)I) \tag{3}
$$

action expert $v_\theta$ 는 다음의 Flow Matching objective 를 최소화함으로써 conditional vector field 를 예측하도록 학습된다.

$$
\mathcal{L}_{\mathrm{FM}}=\mathbb{E}_{s\sim U[0,1],A_t,\epsilon}\left\|v_\theta(A_{t,s},O_t,s)-(A_t-\epsilon)\right\|^2 \tag{4}
$$

여기서 target velocity 는 linear probability path 로부터 도출된 ideal vector field $A_t-\epsilon$ 으로 주어진다.

$\pi_0$ 를 따라 저자는 joint sequence $[O_t,A_t]$ 를 modeling 하기 위해 blockwise causal attention 을 구현한다.

* sequence 는 $[I_t^1,I_t^2,I_t^3,T_t]$, $[s_t]$ 및 $[a_t,a_{t+1},\ldots,a_{t+T-1}]$ 의 3 개의 서로 다른 functional block 으로 분할될 수 있다.
* 이러한 block 사이에는 causal mask 가 적용되어 각 block 의 token 은 자신의 block 및 이전 block 에 있는 token 에만 attend 할 수 있다.
* 반대로 동일한 block 내의 모든 token 은 bidirectional attention 을 사용하며 서로에게 attend 할 수 있다.

이러한 configuration 은 action expert 가 이용 가능한 모든 observation knowledge 를 활용할 수 있도록 보장하면서 미래 action token 에서 현재 observation representation 으로의 information leakage 를 방지한다.

manipulation environment 내의 spatial awareness 를 명시적으로 포착하고 robot 의 execution robustness 를 더욱 향상하기 위해 저자는 최근 연구에서 영감을 받은 vision distillation 접근법을 채택한다.

* 구체적으로 저자는 3-view operational image 에 대응하는 learnable query $[Q_t^1,Q_t^2,Q_t^3]$ 를 적용한다.
* depth information 을 통합하기 위해 이러한 query 는 VLM 에 의해 처리된 후 LingBot-Depth 의 depth token $[D_t^1,D_t^2,D_t^3]$ 과 align 된다.

저자는 다음 distillation loss $\mathcal{L}_{\mathrm{distill}}$ 을 최소화하여 VLM 의 learnable query 와 LingBot-Depth token 을 align 한다.

$$
\mathcal{L}_{\mathrm{distill}}=\mathbb{E}_{Q_t}\left|\operatorname{Proj}(Q_t)-D_t\right| \tag{5}
$$

여기서 $\operatorname{Proj}(\cdot)$ 는 dimensional alignment 를 위해 cross-attention 을 적용하는 projection layer 이다. 이러한 통합은 LingBot-VLA model 에 geometric information 을 주입하여 복잡한 manipulation task 에 대한 정밀한 perception 을 가능하게 한다.

## 4.2 Training Efficiency Optimization

action data 는 본질적으로 high-frequency 이므로 distributed training 및 operator optimization 을 포괄하는 매우 효율적인 pipeline 을 구축하는 것이 필수적이다. 저자의 optimization methodology 는 다음과 같이 구성된다.

* **Distributed Strategy:** VLA model 은 일반적으로 중간 규모의 parameter 수를 가지지만, GPU memory occupancy 와 training throughput 사이의 최적의 trade-off 를 달성하는 것은 여전히 필수적이다.
  * 저자는 Zero Redundancy Optimizer (ZeRO) 의 매우 효율적인 PyTorch 구현인 Fully Sharded Data Parallel (FSDP) 을 사용하여 optimizer state, model parameter 및 gradient 를 shard 함으로써 memory footprint 를 최소화한다.
  * VeOmni 에서 제안된 Hybrid Sharded Data Parallel (HSDP) 접근법에서 영감을 받아 저자는 action expert module 전용의 특정 'shard group' 을 구성한다. 이 strategy 는 과도한 parameter sharding 과 관련된 communication overhead 를 효과적으로 완화한다.
  * 추가로 저자는 numerical stability 를 보장하기 위해 `torch.float32` 에서 reduction 을 수행하고 storage 및 communication 에는 `torch.bfloat16` 을 사용하는 mixed-precision policy 를 구현한다.
* **Operator-Level Optimization:** 저자의 architecture 내에서 vision, language 및 action 의 multimodal fusion 은 근본적으로 sparse attention 과정이다.
  * 이를 해결하기 위해 저자는 FlexAttention 을 활용하여 computation 을 최적화한다.
  * 또한 kernel launch overhead 를 줄이고 memory bandwidth utilization 을 최대화하기 위해 `torch.compile` 을 통한 operator fusion 을 적용한다.

# 5. Experiments

## 5.1 Large-scale Real-world Benchmark

저자는 multi-embodiment generalization 과 real-world robustness 를 엄격하게 평가하기 위해 설계된 LingBot-VLA 의 large-scale empirical evaluation 을 수행한다. 저자의 experimental framework 는 다음의 3 가지 핵심 component 로 구성된다.

* (1) 서로 다른 4 개의 상용 platform 에 걸친 25 대의 physical robot.
* (2) 39,000 개의 expert demonstration 과 다양한 100 개의 manipulation task 로 구성된 GM-100 benchmark.
* (3) 동일한 training 및 testing condition 에서 LingBot-VLA 와 3 개의 state-of-the-art baseline 을 비교하는 22,500 회의 trial 을 생성하는 controlled evaluation protocol.

### 5.1.1 Hardware Platforms

저자는 AgileX, Agibot G1, Galaxea R1Pro 및 Leju KUAVO 4 Pro 의 서로 다른 4 개의 robotic platform 에 걸쳐 실험을 수행한다. 3 개의 embodiment 모두 parallel-jaw gripper 를 갖춘 dual-arm configuration 을 특징으로 한다. robust perception 을 보장하기 위해 각 robot 에는 여러 camera, 즉 2 개의 wrist-mounted camera 와 사람의 눈과 같은 egocentric perspective 를 포착하기 위한 1 개의 head-mounted camera 가 장착되어 있다. 모든 task 는 tabletop-based task 이며, embodiment 의 chassis 와 waist 는 제자리에 단단하게 고정된다.

### 5.1.2 Data Collection and Processing

각 GM-100 task 에 대해 저자는 높은 data quality 및 environmental diversity 를 보장하도록 설계된 standardized protocol 에 따라 teleoperation 을 통해 expert demonstration 을 수집한다.

* **Trajectory Volume:** 3 개의 platform 에 걸쳐 task 당 150 개의 raw trajectory 를 수집한다. execution quality (task completion, motion smoothness 및 protocol adherence) 를 기준으로 순위를 매겨 상위 130 개를 training 에 사용한다. 모든 trajectory 는 GM-100 task specification 을 엄격하게 따른다.
* **Standardized Objects:** 여러 장소에서의 reproducibility 를 보장하기 위해 task object 는 GM-100 material specification 에 따라 표준화되고 조달된다.
* **Environmental Diversity:** 특정 spatial configuration 에 대한 overfitting 을 방지하고 task-relevant invariance 의 학습을 촉진하기 위해 각 trajectory 에 대해 workspace 내에서 object pose (position 및 orientation) 를 무작위화한다.
* **Teleoperation Guidelines:**
  * (1) collision 을 방지하기 위해 end-effector 와 workspace surface 사이의 간격을 유지한다.
  * (2) 부드러운 manipulation 을 위해 object contact 단계에서 velocity 를 줄인다.
  * (3) 신뢰할 수 있는 policy training 을 위해 episode 의 시작 및 종료 시점에 서로 구별되는 image observation 을 보장한다.
* **Automated Filtering:** algorithmic screening procedure 는 technical anomaly 를 보이는 episode 를 자동으로 제외한다.
* **Manual Review:** human reviewer 는 동기화된 multi-view video stream 을 사용하여 filtering 된 dataset 을 검증한다. 불필요한 object 를 포함하거나 task protocol 에서 벗어난 episode 는 제거한다.

고빈도 atomic action 의 semantic distribution 및 action category 의 diversity 를 분석하기 위해 저자는 Fig. 3a 및 Fig. 3b 에 제시된 바와 같이 training set 과 testing set 에서 가장 빈번하게 등장하는 atomic action 을 word cloud 로 시각화한다.

![Figure 3](images/image-111.png)

* quantitative analysis 는 test set 의 atomic action 중 약 50% 가 training 에서 가장 빈번하게 등장하는 상위 100 개의 action 에 포함되지 않음을 보여준다.
* 이러한 상당한 차이는 저자의 test set 의 diversity 를 강조하며, model 의 generalization capability 에 대한 엄격한 평가를 보장한다.

### 5.1.3 Benchmarking and Evaluation Protocol

저자는 architecture 의 performance 를 분리하여 평가하기 위해 엄격하게 통제된 실험 조건에서 LingBot-VLA 를 3 개의 state-of-the-art VLA model 인 $\pi_{0.5}$, GR00T N1.6 및 WALL-OSS 와 체계적으로 비교한다.

* **Standardized Training:** 모든 model 은 공개된 pre-trained checkpoint 에서 시작하여 동일한 post-training pipeline 을 사용해 fine-tune 된다. 공정한 비교를 보장하기 위해 검증된 dataset (task 당 filtering 된 130 개의 trajectory) 및 일관된 hyperparameter (i.e., batch size = 256, epochs = 20) 를 적용한다.
* **Strict Machine-Task Pairing:** hardware 로 인한 variance 를 제거하기 위해 data collection 에 사용된 바로 그 robot unit 에서 평가를 수행한다. 모든 model 은 동일한 hardware-task pair 에 대해 무작위 순서로 순차적으로 test 된다. 예를 들어 'Stack Bowls' task 에서 모든 model 은 AgileX, Agibot G1 및 Galaxea R1Pro platform 각각에서 동일한 unit 을 사용하여 평가된다.
* **Controlled Evaluation Setup:** testing condition 은 standardized protocol 을 따르며, 일관된 task specification 을 유지하는 동시에 object position 및 orientation 을 무작위화하여 data collection procedure 를 재현한다. 이를 통해 memorization 이 아닌 generalization 을 평가하도록 보장한다.
* **Inference and Recording:** statistical robustness 를 위해 각 model 에 대해 task-robot pair 당 15 회의 trial 을 수행한다. evaluation environment 는 일정하게 유지되며, transparency 를 위해 포괄적인 data (e.g., third-person view, robot state 및 model prediction) 를 rosbag format 으로 기록한다. 검증 가능한 benchmark 를 확립하기 위해 이러한 recording 은 open-source 로 공개될 예정이다.

### 5.1.4 Evaluation Metrics

저자는 task completion 과 partial progress 를 모두 포착하는 2 가지 metric 을 사용하여 model performance 를 평가한다.

* **Success Rate (SR):** 3 분의 time limit 내에 model 이 모든 task step 을 완료한 trial 의 비율이다. 이 주요 metric 은 model 의 real-world deployment 가능성을 반영한다.
* **Progress Score (PS):** 순차적인 subtask checkpoint 를 통해 progress 를 추적하여 partial task completion 을 측정한다.
  * 예를 들어 6-step 'Stack Bowls' task 에서 step 1–4 를 완료하지만 step 5 에서 실패하면 $\frac{4}{6}\approx0.67$ 의 score 를 얻는다.
  * 이 diagnostic metric 은 failure mode 를 드러내고 partial success 에 보상을 부여한다.
* **Termination Criteria:** 다음과 같은 경우 trial 이 종료된다.
  * (1) 연속해서 3 회의 subtask failure 가 발생하는 경우.
  * (2) safety-critical event (e.g., collision) 가 발생하는 경우.
  * progress 는 종료 이전에 완료된 subtask 를 기반으로 scoring 된다.

저자는 cross-embodiment generalization 을 평가하기 위해 100 개의 task 에 걸친 전체 SR 및 PS 와 robot type 에 따라 구분된 platform 별 metric 을 보고한다.

## 5.2 Comparison on Real-world Benchmark

Tab. 1 에 제시된 바와 같이 저자는 3 개의 platform 에 걸쳐 저자의 2 가지 LingBot-VLA variant 를 3 개의 강력한 baseline 과 비교한다.

![Table 1](images/image-112.png)

* 모든 platform 에서 LingBot-VLA w/o depth 는 SR 및 PS metric 모두에서 WALL-OSS 와 GR00T N1.6 보다 상당히 우수한 성능을 보인다.
* depth-based spatial information 을 통합함으로써 LingBot-VLA w/ depth 는 3 개의 embodiment 에 걸쳐 $\pi_{0.5}$ 대비 평균 4.28% 의 SR 향상 및 7.76% 의 PS 증가를 달성한다.
* 특히 GR00T N1.6 은 Agibot G1, AgileX 및 Leju KUAVO 4 Pro embodiment 에서는 보통 수준의 성능을 보이지만, Galaxea R1Pro platform 에서는 $\pi_{0.5}$ 에 필적하는 SR 및 PS 를 달성한다.
  * 이는 pre-training 동안 Galaxea R1Pro data 가 광범위하게 포함되었기 때문이며, pre-training 이 높은 structural similarity 를 갖는 downstream task 에서 performance 를 상당히 향상할 수 있음을 나타낸다.
* 전체 세부 test result 는 Appendix 의 Tab. S1–S8 에서 확인할 수 있다.

## 5.3 Comparison on Simulation Benchmark

Tab. 2 에서 저자는 RoboTwin 2.0 suite 내의 대표적인 50 개 manipulation task 에 걸쳐 simulation performance 를 평가한다. pre-trained checkpoint 에서 시작하여 각 model 은 RoboTwin dataset 에서 추가로 fine-tune 되었다.

![Table 2](images/image-113.png)

* multi-task generalization 을 평가하기 위해 저자는 모든 model 을 clean scene 의 2,500 개 demonstration (task 당 50 개) 및 고도로 randomized 된 scene 의 25,000 개 demonstration (task 당 500 개) 에서 학습한다.
  * randomization factor 는 다양한 background, tabletop clutter, table-height perturbation 및 다양한 lighting condition 을 포함한다.
* $\pi_{0.5}$ baseline 과 비교하여 LingBot-VLA 는 RoboTwin 2.0 multi-task setting 에서 뚜렷한 발전을 보여준다.
  * 구체적으로 LingBot-VLA w/o depth 는 clean environment 에서 3.76% 이상, randomized scenario 에서 8.58% 의 절대적인 success rate 증가를 달성한다.
  * learnable query-based alignment 를 사용함으로써 depth information 의 통합은 LingBot-VLA 가 LingBot-Depth model 로부터 풍부한 spatial prior 를 효과적으로 추출할 수 있도록 한다.
  * 이 접근법은 clean configuration 과 randomized configuration 에서 각각 5.82% 및 9.92% 의 절대적인 차이로 baseline model 을 능가한다.
* 세부 result 는 Appendix 의 Tab. S9 를 참조한다.

## 5.4 Training Throughput Analysis

서로 다른 framework 에서 VLA model 의 training efficiency 를 포괄적으로 평가하기 위해 저자는 3 개의 open-source codebase (i.e., StarVLA, Dexbotic 및 OpenPI) 를 비교 baseline 으로 선택하였다. 공정한 비교를 보장하기 위해 모든 실험은 표준화된 $\pi$-like model architecture 를 사용하여 LIBERO dataset 에서 수행되었다.

서로 다른 codebase 에서 VLM implementation 이 상이하다는 점을 고려하여, 저자는 baseline 과의 직접적인 alignment 및 비교를 용이하게 하기 위해 자체 codebase 내에서 Qwen2.5-VL-3B-$\pi$ model 과 PaliGemma-3B-pt-224-$\pi$ model 을 모두 재현하였다. training configuration 과 관련하여 모든 실험의 local batch size 를 32 로 표준화하였다.

StarVLA 와 Dexbotic 은 distributed training 에 기본적으로 ZeRO 를 사용하는 반면, 저자의 codebase 는 이에 대응하는 FSDP2 strategy 를 사용한다는 점에 유의할 필요가 있다. 반면 OpenPI 는 본질적으로 더 낮은 communication overhead 를 발생시키는 DDP 를 사용한다. 저자는 sample throughput (samples/s) 을 주요 evaluation metric 으로 채택하였다.

Fig. 4a 및 Fig. 4b 는 각각 Qwen2.5-VL-3B-$\pi$ model 과 PaliGemma-3B-pt-224-$\pi$ model 에 대한 저자의 codebase 와 baseline 간 training efficiency 비교를 보여준다.

![Figure 4](images/image-114.png)

* 결과는 저자의 codebase 가 두 model setting 모두에서 가장 빠른 training speed 를 달성했음을 보여준다.
* 또한 해당 figure 는 8, 16, 32, 128 및 256 개의 GPU configuration 에 걸친 training throughput 을 theoretical linear scaling limit 와 함께 상세히 보여준다.
* data 는 저자의 solution 이 우수한 throughput 을 제공할 뿐만 아니라 GPU 수가 증가함에 따라 theoretical limit 에 근접하는 뛰어난 scaling efficiency 를 보인다는 것을 나타낸다.

## 5.5 Ablation Studies

### 5.5.1 Scaling Experiments

pre-training data 의 scaling law 를 평가하기 위해 저자는 benchmark 에서 추출한 대표적인 25 개의 task 로 구성된 subset 에서 실험을 수행한다. Fig. 5a 및 Fig. 5b 에 제시된 바와 같이 pre-training data 의 duration 이 3,000 시간에서 20,000 시간으로 증가함에 따라 progress rate 와 success rate 모두 일관된 상승 추세를 보인다.

![Figure 5](images/image-115.png)

* 이는 real-world pre-training data 를 scale up 하는 것이 다양한 downstream task 및 embodiment 에 걸친 generalization 과 performance 향상에 기여함을 나타낸다.
* 또한 3 개의 embodiment (i.e., Agibot G1, AgileX 및 Galaxea R1Pro) 각각의 추세는 대체로 aggregate performance 와 일치하며, 관찰된 scaling law 가 robust 하고 특정 platform 에 국한되지 않음을 시사한다.
* 이러한 결과는 generalist policy 의 capability 를 향상하는 데 있어 저자의 scaling approach 가 효과적임을 검증한다.

### 5.5.2 Data-efficient Analysis

large-scale real-world benchmarking protocol 에 따라 저자는 Agibot G1 platform 에서 data-efficient post-training 실험을 수행하기 위해 GM-100 dataset 에서 대표적인 8 개의 task 를 선택하였다. Fig. 6 에 제시된 바와 같이 다음과 같은 결과를 얻었다.

![Figure 6](images/image-116.png)

* task 당 단 80 개의 demonstration 이라는 제한된 budget 에서도 LingBot-VLA 는 전체 130 개의 demonstration set 을 사용하는 $\pi_{0.5}$ 보다 Progress Rate 와 Success Rate 모두에서 우수한 성능을 보인다.
* 특히 post-training data 의 volume 이 증가함에 따라 LingBot-VLA 와 $\pi_{0.5}$ 사이의 performance margin 이 크게 확대되며, 이는 우수한 data efficiency 및 scalability 를 보여준다.

# 6. Conclusion

저자는 large-scale real-world data 와 최적화된 codebase 를 통해 우수한 generalizability 및 training efficiency 를 달성하는 foundation model 인 LingBot-VLA 를 소개하였다. 100 개의 task 에 걸친 저자의 포괄적인 평가는 저자의 model 이 경쟁 model 보다 명확하게 우수한 성능을 달성하며 강력한 performance 와 폭넓은 generalizability 를 보여준다는 것을 입증한다. open science 를 촉진하기 위해 저자는 code, model 및 benchmark data 를 공개한다. 향후 연구는 single-arm 및 mobile robotic data 를 통합하여 model versatility 를 확장하는 데 중점을 둘 것이며, 이를 통해 제약 없는 environment 에서 더욱 다양하고 이동 가능한 manipulation capability 를 위한 기반을 마련한다.
