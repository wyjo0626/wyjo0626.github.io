---
slug: MolmoAct
title: "MolmoAct: Action Reasoning Models that can Reason in Space"
tags: [VLA, Foundation, MolmoAct, Action Reasoning]
---

논문 및 이미지 출처 : <https://arxiv.org/pdf/2508.07917>

# Abstract

Reasoning 은 목적이 있는 action 의 핵심이지만, 대부분의 robotic foundation model 은 perception 과 instruction 을 control 에 직접 mapping 하므로 adaptability, generalization 및 semantic grounding 이 제한된다. 저자는 perception, planning, control 을 구조화된 3 단계 pipeline 을 통해 통합하는 robotic foundation model 의 한 유형인 Action Reasoning Models (ARMs) 를 소개한다. 저자의 model 인 MolmoAct 는 observation 과 instruction 을 depth-aware perception token 으로 encoding 하고, 편집 가능한 trajectory trace 형태의 mid-level spatial plan 을 생성하며, 정확한 low-level action 을 예측하여 설명 가능하고 steerable 한 behavior 를 구현한다.

MolmoAct-7B-D 는 simulation 및 real-world setting 에서 강력한 성능을 달성한다.
* SimplerEnv Visual Matching task 에서 70.5% 의 zero-shot accuracy 를 달성하여 closed-source $\pi_0$ 및 GR00T N1.5 를 능가한다.
* LIBERO 에서 평균 86.6% 의 success rate 를 달성하며, long-horizon task 에서 ThinkAct 대비 +6.3% 의 향상을 보인다.
* Real-world fine-tuning 에서 $\pi_0$-FAST 대비 single-arm 및 bimanual task progression 이 각각 +10% 및 +22.7% 향상된다.
* Out-of-distribution generalization 에서 baseline 을 +23.3% 능가하며, open-ended instruction following 과 trajectory steering 에서 가장 높은 human-preference score 를 달성한다.

또한 저자는 다양한 scenario 와 task 에 걸쳐 10,000 개 이상의 고품질 robot trajectory 로 구성된 mid-training robot dataset 인 MolmoAct Dataset 을 최초로 공개한다. 이 dataset 을 사용한 training 은 base model 대비 전반적인 성능을 평균 5.5% 향상시킨다. 저자는 모든 model weight, training code, MolmoAct Dataset 및 action reasoning dataset 을 공개함으로써 MolmoAct 를 state-of-the-art robotics foundation model 이자 grounded reasoning 을 통해 perception 을 목적이 있는 action 으로 변환하는 ARM 을 구축하기 위한 공개 blueprint 로 확립한다.

# 1. Introduction

Reasoning 은 의도를 가지고 행동할 수 있게 한다. 컵을 향해 손을 뻗거나 방 안을 이동하기 전에, 인간은 무의식적으로 context, goal 및 constraint 를 고려하여 perception 을 목적 있는 행동으로 전환한다. 세계에 대한 물리적 경험에 기반한 이러한 과정은 인간의 action 을 일관되고 적응 가능하며 설명 가능하게 만든다. Robot 이 이와 같이 자연스럽게 작동하려면 image 와 instruction 을 robot control 에 mapping 하는 것 이상을 수행해야 한다. 즉, reasoning 하는 법을 학습해야 한다.

Large language model 및 vision model 에서 나타난 빠른 generalization 향상과 대조적으로 robotics 의 발전은 뒤처져 왔다. Vision-Language-Action (VLA) model 은 물리적 agent 에 유사한 capability 를 부여하는 것을 목표로 하지만, 아직 동일한 수준의 flexibility 또는 robustness 에 도달하지 못했다. Dataset collection 및 model scaling 에 대한 막대한 노력에도 불구하고 현재의 VLA 는 여전히 취약하고 불투명하다. Task, scene 또는 embodiment 간 transfer 에 어려움을 겪으며, robot 이 특정 action 을 다른 action 대신 선택한 이유에 대한 통찰을 거의 제공하지 못한다.

이러한 격차는 제한된 data 뿐만 아니라 구조의 부족에서도 비롯된다. Language 및 vision task 는 풍부하고 느슨하게 labeling 된 web-scale data 의 이점을 얻는 반면, robotics 는 fine-grained embodied interaction 을 요구하며, 이러한 data 는 수집 cost 가 높고 모호하며 scale 을 확대하기 어렵다. 그러나 동시에 language model 은 brute-force scaling 에서 structured learning 으로 전환하기 시작했다. 즉, reasoning, abstraction 및 control 을 지원하는 intermediate representation 을 구축하는 방향으로 나아가고 있다. 저자는 robotics 역시 동일한 방향으로 나아갈 수 있으며, 그렇게 해야 한다고 본다.

저자는 structured reasoning pipeline 을 통해 perception, planning, control 을 통합하는 완전히 공개된 Action Reasoning Model (ARM) 계열인 MolmoAct (Multimodal Open Language Model for Action) 를 소개한다. MolmoAct 는 language instruction 을 해석하고, 환경을 감지하며, spatial plan 을 생성하고, 이를 부드럽고 goal-directed 한 trajectory 로 실행하는 방법을 학습한다.
* Model 은 먼저 depth-aware perception token 의 autoregressive prediction 을 통해 observation 과 instruction 을 구조화된 2.5D representation 으로 encoding 한다.
* 이러한 token 은 mid-level planning representation 의 생성을 conditioning 하며, 이를 image space 에서 visual trace 로 시각화하면 정확한 low-level robot action 의 prediction 을 guide 한다.
* 이러한 3 단계 reasoning architecture 를 통해 MolmoAct 는 Fig. 1 에서와 같이 설명 가능하고 steerable 한 behavior 를 생성할 수 있다.

![Figure 1](images/image-98.png)

MolmoAct 의 structured design 은 강력한 성능과 높은 explainability 를 모두 제공한다.
* LIBERO 및 SimplerEnv (Google Robot) 와 같은 표준 benchmark 에서 MolmoAct 는 GR00T N1.5, $\pi_0$ 및 $\pi_0$-FAST, RT-1, TraceVLA 를 포함한 경쟁력 있는 baseline 을 일관되게 능가한다.
* Open-ended language instruction following 에 대한 arena-style human evaluation 에서 MolmoAct 는 baseline 보다 선호되며, 상당히 높은 Elo rating 을 달성한다.
* Model 은 lightweight fine-tuning 을 통해 새로운 task 에 더욱 효과적으로 적응하며, efficiency 측면에서 다른 강력한 baseline 을 능가한다.
* 또한 simulation 및 real-world setting 모두에서 다양한 환경과 task perturbation 에 대해 잘 generalize 한다.
* Visual reasoning trace 는 model 의 decision-making 에 대한 설명 가능한 관점을 제공하는 동시에 trajectory line 을 편집하여 직접 action steering 을 수행할 수 있게 한다. 저자는 이러한 접근이 모호성을 수반할 수 있는 language command 보다 더 신뢰할 수 있음을 확인한다.

MolmoAct 는 모든 측면에서 완전히 공개되어 있다. 저자는 model weight, training code 및 action reasoning dataset 의 모든 구성 요소를 공개한다. 저자는 MolmoAct 가 높은 성능의 robotics foundation model 을 넘어, reasoning 하는 agent 를 구축하기 위한 blueprint 로 기능하며 reasoning 을 통해 perception 을 목적이 있는 action 으로 변환하기를 목표로 한다.

# 2. MolmoAct

MolmoAct 는 robotic manipulation 을 위한 완전한 open-source action reasoning model (ARM) 이다. Molmo 를 기반으로 구축되며, vision encoder, vision-language connector 및 large language model (LLM) 로 구성된 vision-language backbone 을 재사용한다. Molmo 가 language 및 vision 에 대한 chain-of-thought reasoning 을 지원하는 반면, MolmoAct 는 이러한 capability 를 확장하여 grounded action sequence 를 생성한다. Model 은 BC-Z, BridgeData V2 및 RT-1 로 구성된 Open X-Embodiment (OXE) mixture 의 subset 과 저자가 자체적으로 수집한 MolmoAct Dataset 을 사용하여 training 된다.

이후 section 에서는 VLM 에 대한 preliminaries (Sec. 2.1), action tokenization 을 통해 VLM 을 action prediction 에 적응시키는 방법 (Sec. 2.2), Molmo 를 action reasoning model (ARM) 로 변환하는 방법 (Sec. 2.3), 그리고 visual reasoning trace 를 통해 action 을 steering 하는 접근법 (Sec. 2.4) 을 설명한다.

## 2.1 Vision Language Model

Action model 에 visual 및 linguistic world knowledge 를 부여하기 위해 저자는 vision-language model (VLM) 을 기반으로 한다. 대부분의 현대 VLM 은 다음 3 가지 구성 요소를 공유한다.
* Image 를 patch-level embedding 으로 변환하는 visual encoder
* 이러한 visual feature 를 language model 의 input space 에 mapping 하는 projection module
* Large language model (LLM) backbone

이러한 구성 요소는 일반적으로 paired 또는 interleaved image-text data 에 대해 next-token prediction objective 로 training 된다.

저자의 연구는 이러한 표준 design 을 따르는 Multimodal Open Language Model 인 Molmo 를 기반으로 한다. Molmo 는 Vision Transformer (ViT) visual encoder, vision feature 를 language embedding space 로 projection 하기 위한 2-layer MLP connector, 그리고 decoder-only LLM backbone 을 사용한다. 저자의 구현에서는 OpenAI ViT-L/14 336px CLIP 및 ViT-SO400M/14 384px SigLIP2 와 같은 vision encoder 를 OLMo2-7B 및 Qwen2.5-7B 를 포함한 open LLM 과 결합한다.
* MolmoAct-7B-O 는 OpenCLIP 및 OLMo2-7B 기반 VLM backbone 을 사용하여 training 된다.
* MolmoAct-7B-D 는 SigLIP2 및 Qwen2.5-7B 기반 backbone 을 사용하여 training 된다.

Model architecture 및 implementation 에 대한 전체 세부 사항은 Appendix A 를 참조한다.

Backbone 구성 요소의 공개 수준은 서로 다르다. SigLIP2 와 Qwen2.5 는 pre-training 의 전체 세부 사항을 공개하지 않으며, Internet 에서 수집한 large-scale multimodal data 를 사용한 것으로 추정된다. 반면 OLMo2 는 공개된 training dataset (e.g., LAION-2B/5B, Dolma), model weight 및 완전한 training code 를 제공한다. OpenAI CLIP 역시 closed training data 를 사용하지만, MetaCLIP 에서 보여준 것처럼 scratch 부터 재현할 수 있다. 저자는 OpenAI 의 model 이 더 높은 resolution 의 image 에 대해 training 되었으며 Molmo 에서의 이전 선택을 따르기 위해 해당 model 을 사용한다.

MolmoAct 에서는 가능한 경우 이러한 공개 checkpoint 로 vision 및 language 구성 요소를 initialize 하고, Molmo 의 pre-training procedure 를 사용하여 dense captioning data 에 대해 VLM 을 training 한다. 이후 vision-language alignment 를 수행한 뒤 Open X-Embodiment (OXE) mixture 의 subset 과 MolmoAct Dataset 을 사용하여 MolmoAct 의 fine-tuning 을 시작한다. 이를 통해 완전한 reproducibility 를 확보하고, community-driven re-training 및 data curation 과 scaling 에 대한 ablation study 를 지원한다.

![Figure 2](images/image-99.png)

## 2.2 Vision-Language-Action Model

Standalone VLM 은 전문적으로 설계된 prompt 를 제공하더라도 robot 을 직접 control 할 수 없다. Robot 의 action space 및 dynamics 에 대한 representation 이 없으므로 현재 observation 에 대한 high-level planning 만 제공할 수 있다. 정확하고 실행 가능한 command 를 생성하기 위해 저자는 선행 연구를 따라 action prediction 을 vision-language sequence modeling task 로 정의한다.
* 각 action dimension 에 대해 dataset quantile 을 사용하여 normalize 하고, 1 번째 percentile 과 99 번째 percentile 사이를 균일한 폭의 256 개 bin 으로 discretize 한다. 이는 효과적인 granularity 를 유지하면서 outlier 의 영향을 감소시킨다.
* 이를 통해 $N$-dimensional action 은 $[0,255]$ 범위의 $N$ 개 integer 로 표현된다.
* Model 은 next-token prediction objective 로 end-to-end training 되며, loss 는 action token 에 대해서만 계산된다.

선행 연구에서는 256 개의 discretized action bin 을 vocabulary 의 끝부분에서 가져온 256 개의 서로 다른 language token 으로 표현한다. 그러나 continuous action bin 은 ordinal structure 및 local correlation 을 가지는 반면, 임의의 language token 은 사실상 서로 관련이 없다. 이러한 mismatch 는 action codebook 을 학습하기에 좋지 않은 initialization 을 초래한다.

저자는 action space 의 geometry 를 더 잘 반영하는 간단한 대안을 채택한다.
* 먼저 Qwen2 tokenizer 의 마지막 256 개 token 을 식별하고, 각각에 대해 해당 token 의 underlying byte-level BPE symbol 을 사용한다.
* 이후 인접한 bin 이 인접한 symbol 에 mapping 되도록 256 개 bin 에 단조적으로 할당하며, 이것이 action token vocabulary $V_{\text{action}}$ 이 된다.
* 저자는 이러한 BPE symbol 이 인접 action bin 간 유사한 character 를 공유함으로써 action token embedding 에 더 나은 initialization 을 제공한다는 것을 확인한다.

이러한 similarity-preserving initialization 은 optimization 에 더 부드러운 시작점을 제공하며, 실제로 training time 을 상당히 감소시킨다. GR00T N1.5 의 training time 인 50,000 GPU hours 와 대조적으로 MolmoAct 는 단 9,216 GPU hours 로 pre-training 을 수행하며, 이는 5 배 이상의 감소에 해당한다.

## 2.3 Action Reasoning Model

Chain-of-Thought (CoT) 는 복잡한 task 에 대한 Language Model 의 성능을 크게 향상시키는 것으로 나타났다. 마찬가지로 Multimodal Language Model (MLLM) 역시 긴 multimodal context 를 처리하는 데 multimodal Chain of Thought (MCoT) 의 이점을 얻는다. 그러나 이러한 'think-before-you-act' paradigm 은 robotic control policy 에 거의 존재하지 않는다. 일부 연구에서는 VLA 에 reasoning 을 통합하려 하지만, high-level semantic task 를 subtask 로 decomposition 하는 것과 같은 high-level language reasoning 에 집중한다. 이러한 접근은 유용하지만, 정확한 control 에 중요한 2 가지 측면인 depth perception 과 정확한 motion planning 을 간과한다.
* 첫째, 대부분의 VLM 은 RGB image 에 대해서만 training 되므로 robotic manipulation 에 필수적인 depth estimation 과 3D understanding capability 가 부족하다.
* 또한 복잡한 3D trajectory 를 linguistic description 으로 distill 하려는 시도는 종종 spatial 및 temporal information 의 상당한 손실을 초래한다.

이전 접근법과 달리 MolmoAct 는 language 를 통한 intermediate reasoning 을 통합하지 않는다. 대신 저자는 model 이 공간에서 reasoning (reasoning in space) 하도록 학습시킨다. Image 와 instruction 에 conditioning 하여 model 은 depth perception token sequence 를 autoregressively 생성하고, 이어서 의도한 end-effector motion 의 visual reasoning trace 를 생성한 뒤 action token 을 예측한다.

#### Depth Perception Tokens

Depth estimation 은 spatial understanding 및 robot action prediction 의 핵심 측면이다. 대부분의 기존 VLM 과 VLA 는 RGB image input 과 text instruction 에만 output 을 conditioning 한다. Depth estimation 이 부족하기 때문에 spatial understanding 이 요구되는 task 에서 실패한다. 선행 연구는 depth perception token 이 visual-spatial task 에 대한 chain-of-thought reasoning 을 향상시키는 데 효과적임을 보여주었다. 이러한 통찰을 기반으로 저자는 3D 환경에서 fine-grained robotics control 을 가능하게 하는 핵심 요소로 depth estimation 을 활용한다. 이제 reasoning chain 의 각 intermediate step 이 어떻게 정의되는지 살펴본다.

먼저 depth perception token 을 포함하는 auxiliary vocabulary 를 다음과 같이 정의한다.

$$
V_{\text{depth}} = \{\langle\text{DEPTH\_START}\rangle,\langle\text{DEPTH\_END}\rangle\} \cup \{\langle\text{DEPTH\_k}\rangle\}_{k=1}^{N}
\tag{1}
$$

이는 depth 를 표현하는 데 사용되는 discrete token set 이며, $N=128$ 이다. 각 input image 에 대해 target depth string 은 다음과 같이 정의된다.

$$
\mathbf{d}=\left(\langle\text{DEPTH\_START}\rangle\ \langle\text{DEPTH}_{z_1^{\text{depth}}}\rangle\ \ldots\ \langle\text{DEPTH}_{z_M^{\text{depth}}}\rangle\ \langle\text{DEPTH\_END}\rangle\right)\in V_{\text{depth}}.
\tag{2}
$$

* $M=100$ 이며,
* 각각의 $z_i^{\text{depth}}\in\{1,\ldots,N\}$ 은 VQVAE codebook $C=\{c_1,\ldots,c_N\}$ 내의 code 를 indexing 한다.

Codebook 은 pre-trained specialist depth estimator (Depth Anything V2 에서 얻은 depth map 으로 training 됨) 에 의해 생성되며, 해당 estimator 는 dense depth map 을 고정 길이 $M$ 의 index sequence 로 quantize 한다. 각 codebook index 와 $V_{\text{depth}}$ 내 depth token 사이에는 deterministic one-to-one correspondence 가 존재하므로 (i.e., index $k$ 는 $\langle\text{DEPTH\_k}\rangle$ 에 mapping 됨), $\mathbf{d}$ 는 scene 의 depth map 에 대한 discrete 하고 설명 가능한 요약 representation 이다.

저자는 MolmoAct 의 depth perception token prediction 을 grounding 하기 위해 specialist-to-generalist distillation strategy 를 사용한다. Specialist 는 $\mathbf{d}$ 를 ground-truth depth string 으로 생성하고, VLA 는 원본 RGB observation 으로부터 해당 string 을 autoregressively 예측하도록 training 된다. 이를 통해 downstream trajectory 및 action generation 을 conditioning 할 수 있는 형태로 depth 를 내재화한다.

#### Visual Reasoning Trace

Planning 은 robotics 에서 중요한 구성 요소이다. 저자는 language 내의 subtask decomposition 을 통해 planning 하는 대신, 다양한 robot 및 task 에 걸쳐 visual input 과 control output 을 더 잘 align 하기 위해 intermediate 2D representation 을 예측한다. 특히 end-effector 의 2D trajectory 를 생성하고, 다음 action command 와 함께 이러한 trajectory 를 예측하도록 model 을 training 한다. 이는 선행 연구에서 효과적인 것으로 나타난 strategy 이다. 예측된 waypoint 는 각 action 을 정확한 end-effector location 에 align 하는 데 도움을 주며, model 이 fine-grained localization 에 집중하도록 하여 action-prediction accuracy 를 향상시킨다. 이를 위해 저자는 Visual Reasoning Trace 를 도입한다.

특정 image observation 이 주어졌을 때 해당 image 에서의 end-effector visual reasoning trace 를 $L$ 개 point 로 구성된 polyline 으로 정의한다. 여기서 $1\leq L\leq5$ 이다 (i.e., 0–4 개의 line segment).

$$
\tau=(p_1,\ldots,p_L),\qquad p_i=(u_i,v_i).
\tag{3}
$$

* 모든 $p_i=(u_i,v_i)$ 에 대해 point 의 coordinate 는 주어진 image dimension 에 대해 normalize 되어 $u_i,v_i\in\{0,\ldots,255\}$ 가 된다.
* $p_1$ 은 주어진 image 에서 robot end-effector 가 위치한 coordinate 에 해당하며, 나머지 모든 point 는 이후 frame 에서의 end-effector location 이다.
* 전체 polyline 을 구성하기 위해 현재 frame 부터 terminal frame 까지 episode 의 future horizon 에서 point 를 균일하게 subsampling 한다.

#### Action Reasoning Procedure

Depth perception token 과 visual reasoning trace 를 통해 MolmoAct 는 다음 procedure 로 공간에서 action reasoning 을 수행할 수 있다. RGB image observation $I$ 와 language instruction $T$ (action CoT prompt 포함) 가 주어지면, model 은 다음 3 개 token sequence 를 순서대로 autoregressively 생성한다.
* Depth perception token $\mathbf{d}$
* Visual reasoning trace $\tau$
* Action token $\mathbf{a}$, 여기서 $\mathbf{a}=(a_1,\ldots,a_D)\in V_{\text{action}}^D$ 이며 $D$ 는 degree of freedom 이다.

이들은 다음 factorization 에 따라 생성된다.

$$
p(\mathbf{d},\tau,\mathbf{a}\mid I,T)=\prod_{i=1}^{M+2}p(d_i\mid I,T,d_{<i})\times\prod_{j=1}^{L}p(\tau_j\mid I,T,\mathbf{d},\tau_{<j})\times\prod_{k=1}^{D}p(a_k\mid I,T,\mathbf{d},\tau,a_{<k}).
\tag{4}
$$

다시 말해, depth string $\mathbf{d}$ 가 먼저 생성되고, 이후 visual reasoning trace $\tau$ 가 생성되며, 마지막으로 action token $\mathbf{a}$ 가 생성된다. 각 stage 를 앞서 생성된 depth 및 trajectory token 에 conditioning 함으로써 저자는 최종 action 이 추론된 depth 및 계획된 motion sketch 모두에 spatially grounded 되도록 보장한다.

## 2.4 Action Steerability via Visual Reasoning Trace

저자는 steerability 를 test time 에 user-provided instruction 을 사용하여 policy 가 서로 다른 behavior 를 수행하도록 guide 하는 capability 로 정의한다. 기존 VLA system 대부분은 steering 을 위해 language 에만 의존한다. 그러나 language-only steering 은 다음 3 가지 실질적인 문제에 직면한다.
* 단어와 control 간의 신뢰할 수 있는 grounding 을 학습하기 위해 large-scale 의 다양한 고품질 language-action pair corpora 가 필요하다.
* Natural language 는 magnitude, scale 및 endpoint 에 대해 본질적으로 모호하다.
* Post-trained model 은 종종 제한적인 prompting pattern 을 보이므로 out-of-distribution phrasing 에 취약하다.

Manipulation 에서 이러한 문제는 부정확하거나 일관되지 않은 control 로 이어진다. 따라서 저자는 정확하면서도 scalable 한 steering modality 를 추구한다. 모호한 language prompt 에 의존하는 대신, 저자는 user 가 camera image 위에 원하는 end-effector path 를 나타내는 visual reasoning trace $\tau$ 를 직접 그릴 수 있도록 한다. Trace $\tau=(p_1,\ldots,p_L)$ ($1\leq L\leq5$, i.e., 0–4 개의 line segment) 는 RGB image $I$ 위에 overlay 되어 augmented observation $I^+=I\oplus\tau$ 를 구성한다. Visual reasoning trace 는 모호하지 않고 쉽게 편집 가능하며, large-scale text-action corpora 또는 취약한 language pattern 없이도 task 전반에 generalize 한다.

Test time 에 $I$, instruction $T$ 및 user-drawn trace $\tau$ 가 주어지면, 저자는 $I^+=I\oplus\tau$ 를 구성하고 next-step action token $\mathbf{a}=(a_1,\ldots,a_D)$ 을 autoregressively 생성한다.

$$
p(\mathbf{a}\mid I^+,T)=\prod_{k=1}^{D}p(a_k\mid I^+,T,a_{<k}).
\tag{5}
$$

Overlay 된 trace 에 직접 conditioning 함으로써 model 은 user 의 sketch 를 따르는 closed-loop control 을 실행한다. 이를 각 timestep 에서 반복하면 scalable 하고 out-of-distribution phrasing 에 robust 한 정확한 interactive steering 이 가능해진다.

# 3. Data Curation and Generation

MolmoAct 는 다양한 dataset 을 사용하여 training 된다. Pre-training 동안 MolmoAct 는 Multimodal Web Data, Auxiliary Robot Data 및 Action Reasoning Data 에 대해 training 된다. 또한 저자는 Mid-training stage 를 위해 MolmoAct Dataset 을 수집하고 이를 사용하여 training 한다. 아래에서는 각각의 dataset 과 해당 collection process 를 설명하며, 추가 세부 사항 및 example 은 Appendix E 에 제공한다.

## 3.1 Action Reasoning Data

Sec. 2.3 에서 논의한 바와 같이 MolmoAct 는 visuomotor control 을 action chain-of-thought (CoT) 로 augmented 된 autoregressive sequence modeling 문제로 정의한다. 이러한 formulation 을 통해 language 와 robot observation 모두에 conditioning 하여 예측된 depth perception token 및 visual reasoning trace 를 action token 에 추가함으로써 모든 기존 robot action dataset 을 action reasoning data 로 변환할 수 있다. Sec. 3.1 에서는 depth perception token 및 visual reasoning trace 의 ground-truth label 을 생성하는 process 를 상세히 설명하고, MolmoAct 를 training 하기 위해 이들이 action label 과 어떻게 결합되는지 설명한다.

Robot episode 는 일반적으로 timestep sequence 로 구성되며, 각 timestep 은 tuple $(I,T,\mathbf{a})_t$ 로 표현된다.
* $I$ 는 RGB observation image 이다.
* $T$ 는 language instruction 이다.
* $\mathbf{a}$ 는 end-effector space 또는 joint space 에서 정의된 ground-truth action 이다.

임의의 robot data 를 Action Reasoning Data format 으로 변환하기 위해 저자는 episode 내 각 timestep 에 대해 ground-truth Depth Perception Token 및 Visual Reasoning Trace 를 생성한다. 아래에서 Depth Perception Token 및 Visual Reasoning Trace 의 ground-truth label 을 생성하는 세부 사항을 설명한다.

#### Depth Perception Tokens

Demonstration 의 각 frame 에 대한 Depth Perception Token 을 생성하기 위해 저자는 먼저 RT-1, BridgeData V2 및 BC-Z dataset 에서 수집한 tabletop manipulation image 의 10 million 개 depth map 에 대해 VQVAE 를 training 한다.
* DepthAnything-v2 를 사용하여 각 observation RGB image 에 대한 depth map 을 얻는다.
* VQVAE 는 input RGB image 와 해당 depth map 간의 reconstruction loss 를 최소화하기 위해 표준 reconstruction objective 로 20 epoch 동안 training 된다.
* VQVAE 가 training 된 후, 각 observation image 를 VQVAE 로 encoding 하여 latent embedding 을 얻는다.
* 이후 index 와 depth token 간의 one-to-one mapping 을 기반으로 128 dimension 의 learned codebook 을 사용하여 latent embedding 을 표현한다.
* Image 당 100 개 token 으로 표현되도록 training 및 inference 동안 모든 image 를 $320\times320$ px 로 resize 한다.

이를 통해 각 observation image 의 depth map 을 100 개 token 의 tokenized string 으로 표현할 수 있으며, 이를 depth perception token 의 ground-truth labeling 에 사용한다.

#### Visual Reasoning Trace

Demonstration 의 각 frame 에 대한 Visual Reasoning Trace 를 생성하기 위해 저자는 NLP 의 synthetic data generation 과 유사하게 다양한 2D pointing dataset 에 대해 training 된 vision-language model 인 Molmo 를 data generation 에 사용한다. 각 timestep $t$ 에 대해 robot gripper 의 pixel coordinate $(u_t,v_t)$ 를 추출하고 이를 episode 전체에 걸쳐 aggregate 하여 visual reasoning trace 를 얻는다.
* 각 observation frame 에 대해 single-arm robot 은 `point to the robot gripper` 라는 instruction 을, bimanual embodiment 는 `point to the robot gripper on the left/right` 라는 instruction 을 Molmo 에 prompt 로 제공한다.
* Molmo 는 image space 내의 예측된 gripper location 에 해당하는 2D coordinate $(x_t,y_t)\in\mathbb{R}^2$ 및 $(x_t,y_t)\in[0,100]$ 을 반환한다.
* Coordinate value 를 rescale 하여 $(u_t,v_t)\in\mathbb{Z}^2$ 및 $(u_t,v_t)\in[0,255]$ 가 되도록 한다.
* Episode 의 모든 timestep 에 이 query 를 적용하여 frame 당 하나의 gripper location 을 얻는다. 이러한 prediction 을 순차적으로 연결하면 전체 trajectory $\tau$ 를 얻는다.
* Bimanual robot 의 경우 frame 당 2 개의 개별 prompt 를 사용하여 각각 left gripper 및 right gripper 에 대한 $\tau_L$ 및 $\tau_R$ 을 얻는다.

각 timestep $t$ 에서 저자는 $t$ 부터 episode end $e$ 까지 subsequence 를 선택하여 visual reasoning trace 를 구성한다.
* 이는 현재 point $(u_t,v_t)$, 최종 point $(u_e,v_e)$ 및 그 사이에 균일한 간격으로 배치된 최대 3 개의 intermediate point 를 포함한다.
* 사용 가능한 intermediate point 가 3 개 미만인 경우 (i.e., $e-t<4$), 사용 가능한 모든 point 를 포함한다.
* $t=e$ 인 경우 trace 는 하나의 point 만 포함한다.

이를 통해 end-effector 의 future motion 을 표현하는 1–5 개 point 로 구성된 visual reasoning trace 를 얻는다.

#### Auxiliary Robot Data

공간에서 reasoning 하는 MolmoAct 의 capability 를 강화하기 위해 저자는 depth perception token 및 visual reasoning trace 에 사용한 동일한 data generation pipeline 을 확장하여 다음 3 가지 auxiliary supervision dataset 을 curate 한다.
* **Auxiliary Depth Data:** RGB observation 및 language instruction 이 주어지면 model 은 target Depth Perception Token sequence 만 예측한다.
* **Auxiliary Trace Data:** RGB observation 및 language instruction 이 주어지면 model 은 해당 Visual Reasoning Trace 만 예측한다.
* **Trajectory-conditioned Action Data:** $o_t=(I,T,\tau)_t$ 가 주어진다. 여기서 $I$ 는 현재 image, $T$ 는 instruction, $\tau=(p_1,\ldots,p_L)$ 는 ground-truth Visual Reasoning Trace 이다. Model 은 language $T$ 와 trace 가 overlay 된 image $I^+=I\oplus\tau$ 를 input 으로 받아 다음 action 을 예측한다. 저자는 주로 MolmoAct 의 steerability feature 를 활성화하기 위해 Trajectory-conditioned Action Data 를 curate 한다.

각 frame 에 대해 ground-truth label 을 생성한 후, instruction tuning 을 위해 ground-truth Depth Perception Token, Visual Reasoning Trace 및 Action 을 순차적으로 align 하여 action reasoning dataset 을 구성한다. 또한 동일한 data generation approach 를 사용하여 auxiliary robot data 를 얻는다.

## 3.2 MolmoAct Dataset

저자는 실제 가정 환경에서 model 의 전반적인 manipulation 성능과 spatial reasoning 을 향상시키기 위해 MolmoAct Dataset 을 curate 한다. Fig. 4 에 제시된 바와 같이 dataset 은 가정 및 tabletop 환경에서 93 개의 고유한 manipulation task 를 수행하는 single-arm Franka robot 의 10,689 개 고품질 trajectory 를 포함한다. 각 trajectory 의 평균 길이는 112 timestep 이다. Data collection 은 2 개월 동안 이루어졌으며, 엄격한 protocol 을 따르는 5 명의 full-time operator 가 참여했다. 추가 세부 사항은 Appendix E 를 참조한다. MolmoAct Dataset 은 가정 환경과 tabletop 이라는 2 가지 주요 setting 에서의 manipulation data 를 포함한다.

![Figure 4](images/image-101.png)

* **Home Environment Data:** 다양한 가정 환경의 data 를 수집하기 위해 저자는 DROID 와 유사한 lightweight mobile platform 에 single-arm Franka robot 을 장착한다. 이를 통해 robot 을 이동시키고 거실, 주방, 욕실 및 침실에 걸쳐 scene 을 capture 할 수 있다.
  * 각 task 는 특정 가사 작업을 반영하도록 설계된다. E.g., long-horizon task 인 'clean up the dishes' 는 'put the bowl in the dishwasher', 'put the fork in the sink', 'cover the pot' 과 같은 subtask 로 decomposition 된다.
  * 이러한 decomposition 을 통해 policy 는 개별 skill component 를 독립적으로 학습한 후, 이를 더 복잡한 behavior 로 composition 할 수 있다.
  * 총 7,730 개의 trajectory 를 수집했으며, 이는 매우 다양한 scene 에 걸쳐 73 개의 서로 다른 task 와 20 개의 verb 를 포함한다.
* **Tabletop Data:** 저자는 또한 20 개의 atomic task 를 포함하는 2,959 개 tabletop trajectory 를 수집한다. 각 task 는 robustness 및 generalization 을 촉진하기 위해 다양한 object 를 사용하여 수행된다.
  * 각 task 는 atomic motion 으로 decomposition 되고, 단순화된 tabletop 환경에서 강화된다.
  * E.g., 'put the bowl in the dishwasher' task 는 식기세척기 열기, 그릇 grasp 하기, 뒤집기, 내부에 놓기 등의 motion sequence 로 구성된다.
  * 저자는 각각의 atomic motion (open, pick, flip, put, close) 을 분리하고 개별적으로 data 를 수집하여 포괄적인 motion primitive set 을 구축한다.

## 3.3 Multimodal Web Data

선행 연구는 VLM training 에 사용한 data mixture 를 사용하여 VLA 를 co-training 하면 더욱 generalizable 한 policy 를 얻을 수 있음을 보여주었다. 이러한 policy 는 lighting 및 background 변화와 같은 perturbation 에 더 robust 하며, unseen environment 및 object 에 더 잘 generalize 할 수 있다.

저자는 Molmo 의 Supervised fine-tuning stage 에서 사용한 multimodal web data mixture 를 포함한다.
* 일반적인 visual skill 을 위해 academic dataset 인 VQA v2.0, Text VQA, OK-VQA, ChartQA, DocVQA, Infographic VQA, AI2D, A-OKVQA, AndroidControl, ScienceQA, TabMWP, ST-VQA, TallyQA, DVQA, FigureQA 및 PlotQA 를 포함한다.
* Fine-grained understanding 및 pointing 을 위해 PixMo 를 포함한다.
* 또한 language 를 image region 에 grounding 하기 위해 model 이 특정 category 에 해당하는 instance 의 bounding box center 를 예측하도록 하는 LVIS 를 포함한다.

# 4. Training Recipe

MolmoAct 는 먼저 OXE dataset 의 subset 에서 curate 한 action reasoning data 와 auxiliary robot data 및 multimodal web data 에 대해 pre-training 된다. Capability 를 추가로 향상시키기 위해 저자는 특정 downstream task 및 embodiment 에 대해 post-training 하기 전에 MolmoAct Dataset 에 대해 model 을 mid-training 한다. 이 section 에서는 Fig. 2 에 나타난 바와 같이 MolmoAct 의 각 training stage 에서 사용되는 서로 다른 data mixture 및 training configuration 을 설명한다.

## 4.1 Pre-training

첫 번째 training stage 에서 MolmoAct 는 action reasoning data, auxiliary robot data 및 multimodal web data 의 mixture 에 대해 pre-training 된다.
* 모든 robot data 에 대해 RT-1, BridgeData V2 및 BC-Z 로 구성된 OXE subset 을 사용한다. 이는 총 10.5M sample 로 구성되며, 저자의 reasoning in space formulation 을 사용하여 action reasoning data 로 변환한다.
* 또한 auxiliary robot data 인 auxiliary depth data (1.5M), auxiliary trace data (1.5M) 및 trajectory-conditioned action data (10.5M) 를 포함하며, 2M sample 의 multimodal web data 와 co-training 한다.
* Pre-training 동안 Fig. 3 에 나타난 바와 같이 다음의 sampling rate 를 사용한다.
  * Action reasoning data 및 trajectory-conditioned data 각각에 대해 RT-1 (20%), BridgeData V2 (12.5%), BC-Z (7.5%)
  * Auxiliary depth data 및 auxiliary trace data 각각 7.5%
  * Multimodal web data 5%
* MolmoAct 의 pre-training 에 사용된 전체 data mixture 는 총 26.3M sample 에 달한다.

![Figure 3](images/image-100.png)

위에서 언급한 data mixture 를 사용하여 MolmoAct 를 pre-training 하기 위해 저자는 256 개 H100 을 사용하며, batch size 512 에서 100k gradient step 동안 model 을 training 한다. 이는 약 9,728 GPU hours 가 소요된다. 각 training step 에서는 앞서 정의한 sampling rate 에 따라 전체 data mixture 에서 data pair 의 batch 를 무작위로 추출한다. Hyperparameter 의 세부 사항은 Appendix B 에 제시된다.

## 4.2 Mid-training

초기 pre-training stage 이후 저자는 가정 내 manipulation 이라는 target domain 에 밀접하게 align 된 고품질 action reasoning data 를 사용하여 두 번째 mid-training stage 를 수행한다. 구체적으로 MolmoAct Dataset 을 1M 개의 action reasoning data sample 과 추가적인 1M 개의 trajectory-conditioned action data sample 로 구성하며, 저자는 이것이 전반적인 성능 및 action steering 을 향상시키는 데 유익하다는 것을 확인한다.

* MolmoAct Dataset 에 대해 training 하기 위해, 동일한 instruction 과 ground-truth action 을 공유하는 2 개의 side-mounted camera view 및 1 개의 wrist camera view 로 구성된 각 sample 을 각 side view 와 wrist view 를 pairing 하여 2 개의 paired-view training example 로 변환한다.
* Action reasoning data preparation (Sec. 3.1) 에서는 depth perception token 및 visual reasoning trace 를 side view 에서만 생성하며, wrist view 는 추가 information 을 제공하는 데에만 사용한다.
* 이러한 modified dataset 에 대해 128 개 H100 GPU 를 사용하여 batch size 128 에서 50k gradient step 동안 model 을 training 하며, 약 2,304 GPU hours 가 소요된다.

추가 hyperparameter 및 optimization 세부 사항은 Appendix B 에 제공된다.

## 4.3 Post-training

Mid-training 이후 저자는 새로운 task 및 embodiment 에 빠르게 적응하기 위해 최종 post-training stage 를 수행한다. 새로운 task 에 대해 task 당 30–50 개의 tele-operated demonstration 으로 구성된 작은 set 을 수집하고, 각 timestep 에 대한 perception token 및 visual reasoning trace 를 생성한다. 이러한 demonstration 은 mid-training data curation 과 동일한 process 를 따라 action reasoning data 및 trajectory-conditioned action data 로 변환되며, 한 가지 중요한 차이점이 있다. 저자는 post-training 동안 action chunking 을 적용하여 action prediction 을 고정 길이 chunk ($N=8$) 로 구성한다.
* 전체 chunk 내 각 action chunk 에 대해 single action 에 적용한 것과 동일한 방식으로 각각을 tokenize 한다.
* 이를 list 로 grouping 한 후 모든 action chunk 를 예측하도록 model 을 autoregressively training 한다.

저자는 parameter-efficient LoRA fine-tuning 을 통해 MolmoAct 를 single-task 또는 multi-task post-training 에 적응시킨다.
* 모든 evaluation 에서 model 의 pre-trained capability 를 보존하기 위해 LoRA rank 를 32, alpha 를 16 으로 고정한다.
* Simulation benchmark (e.g., LIBERO) 의 경우 batch size 128 을 사용하며, real-world task 의 경우 64 를 사용한다.
* Training 하는 gradient step 수는 task 에 따라 달라진다.
* Post-training data 는 일반적으로 front-view 또는 side-view image 와 wrist-view image 의 pair 로 구성되지만, 일부 setup 에서는 여러 wrist view 를 제공한다 (e.g., bimanual scenario).
* 모든 경우에 위에서 설명한 동일한 LoRA 및 training configuration 을 적용한다.

추가 세부 사항은 Appendix B 에서 확인할 수 있다.

# 5. Experimental Evaluation

저자의 experimental evaluation 은 강력한 baseline 에 대해 MolmoAct 를 엄격하게 benchmark 하는 광범위한 study 로 구성된다. 저자는 MolmoAct-7B-D version 의 MolmoAct 를 다음 측면에서 평가한다.
* Pre-training 이후의 'out-of-the-box' capability
* 다양한 task, domain 및 robotic embodiment 에 걸친 post-training adaptability
* Interactive 하고 steerable 한 action reasoning model 로서의 추가 feature

Simulation 및 real-world 모두에서 광범위한 scenario 에 대해 model 을 test 함으로써 저자는 다음 research question 에 답하고자 한다.
1. **Pre-training 이후 MolmoAct 는 training data 와 동일한 distribution 에서 추출된 task 에 대해 얼마나 잘 수행하는가?** 저자는 SimplerEnv simulation benchmark 에서 강력한 VLA model 과 MolmoAct 를 비교하여 이 질문에 답한다.
2. **MolmoAct 는 lightweight post-training fine-tuning 을 통해 새로운 task, domain 및 embodiment 에 얼마나 효과적으로 적응하는가?** 저자는 LoRA 로 MolmoAct 를 fine-tuning 하고 LIBERO simulation suite 에서 강력한 baseline 과 비교한다. 이후 single-arm 및 bimanual Franka arm 이라는 2 가지 hardware setup 에서 real-world performance 를 검증하여 embodiment 간 adaptability 를 입증한다.
3. **MolmoAct 는 training distribution 을 벗어나 얼마나 효과적으로 generalize 할 수 있는가?** 저자는 real-world out-of-distribution (OOD) test 및 SimplerEnv 의 variant-aggregation experiment 를 통해 이를 조사한다.
4. **MolmoAct Dataset 을 사용한 mid-training 은 MolmoAct 의 generalist performance 를 어떻게 향상시키는가?** 저자는 real-world evaluation 에서 ablation experiment 를 통해 MolmoAct Dataset 에 대한 mid-training 이 있는 경우와 없는 경우의 MolmoAct 성능을 비교하여 이를 조사한다.
5. **MolmoAct 는 language command 를 얼마나 효과적으로 따르는가?** 저자는 human evaluator 가 free-form prompt 를 제공하고 각 model 의 결과 action 을 평가하는 open-ended simulation setup 에서 MolmoAct 를 강력한 baseline 과 비교한다.
6. **MolmoAct 는 얼마나 steerable 하며, 이러한 steerability 가 user interaction 을 어떻게 향상시킬 수 있는가?** 저자는 interface 에 trajectory cue 를 sketch 하여 MolmoAct 를 guide 하고 그 response 를 분석하는 광범위한 real-world ablation 을 수행하며, 이후 그에 따른 human-robot interaction dynamics 를 조사한다.

## 5.1 MolmoAct After Pre-training

#### Evaluation Setup and Baselines

저자는 먼저 MolmoAct 의 zero-shot capability, 즉 pre-training 직후 task-specific fine-tuning 을 수행하기 전의 capability 를 평가한다. Pre-training 을 위해 large-scale private robot dataset 및 전체 OXE dataset 에 의존하는 $\pi_0$, GR00T N1.5 및 기타 proprietary VLA model 과 달리, MolmoAct 는 Sec. 4.1 에 상세히 설명된 바와 같이 OXE subset (구체적으로 BC-Z, BridgeData V2 및 RT-1) 에서 filtering 하여 curate 한 action reasoning data 와 multimodal web data 및 auxiliary robot data 만을 사용하여 training 되었다. 이는 약 26.3M sample 에 해당하며, pre-training 에 최소 903M sample 을 사용하는 $\pi_0$ 보다 한 order of magnitude 작은 규모이다.

MolmoAct 의 out-of-the-box generalization 을 평가하기 위해 저자는 WidowX 및 Google Robot platform 에 걸쳐 visual-matching task 와 variant-aggregation task 를 모두 포함하는 SimplerEnv benchmark 를 사용한다 (세부 사항은 Appendix D.1 참조). MolmoAct 의 pre-training distribution 은 Google Robot visual-matching task 와 가장 잘 align 되어 있으므로, 저자는 in-distribution performance 와 pre-training capability 를 최대한 독립적으로 평가하기 위해 이 suite 에 집중한다.

저자는 MolmoAct-7B-D-Pretrain 을 TraceVLA, RT-1X, OpenVLA, RoboVLM, Emma-X, $\pi_0$ 및 $\pi_0$-FAST, Octo, Magma, HPT, SpatialVLA, GR00T N1.5 를 포함하는 generalist policy set 과 비교한다. 대부분의 baseline 은 zero-shot setting 에서 평가되며, 일부는 fine-tuning 이후에도 test 된다. 또한 더 많은 pre-training data 가 주어졌을 때의 capacity 를 평가하기 위해 MolmoAct-7B-D-Pretrain 을 OXE 의 RT-1 subset 에 대해 추가적으로 fine-tuning 한다.

#### Evaluation Results

Tab. 1 은 SimplerEnv 평가 결과를 제시한다.

![Table 1](images/image-102.png)

* MolmoAct-7B-D-Pretrain 은 SimplerEnv visual-matching suite 에서 70.5% 의 success rate 를 달성하여 강력한 zero-shot performance 를 보이며, GR00T N1.5, $\pi_0$, $\pi_0$-FAST 및 Magma 와 같은 baseline 을 능가한다.
* 동일한 OXE 의 RT-1 subset 에 대해 fine-tuning 하면 MolmoAct-7B-D 의 성능은 71.6% 로 향상되며, Tab. 1 에 나타난 바와 같이 Magma 를 3.2% 능가한다.

이러한 결과는 MolmoAct 가 효과적인 zero-shot generalist 이자 fine-tuned deployment 를 위한 강력한 initialization 임을 나타낸다.

## 5.2 Fast Adaptation of MolmoAct in Post-training

#### Evaluation Setups and Baselines

Post-training 이후 MolmoAct 의 빠른 adaptation 을 평가하기 위해 저자는 simulation 및 real-world setting 에서 MolmoAct 를 평가한다.

* **Simulation:** 저자는 LIBERO simulation benchmark 에서 평가한다. 이 benchmark 는 simulation 내 Franka Emika Panda arm 으로 구성되며, demonstration 은 front-view 및 wrist-view camera image ($256\times256$ px), language instruction 및 delta end-effector pose action 을 포함한다.
  * 저자는 선행 연구를 따라 LIBERO-Spatial, LIBERO-Object, LIBERO-Goal 및 LIBERO-Long 의 4 개 task suite 에서 평가한다. 각 suite 는 10 개 task 에 걸쳐 500 개 demonstration 을 포함한다.
  * 선행 연구를 따라 no-op action 및 unsuccessful demonstration 을 filtering 한 modified dataset 에서 training 한다.
  * 또한 각 task suite 에 대한 evaluation 에서 action chunk size 를 $K=8$ 로 설정하며, action reasoning 을 다시 수행하기 전에 전체 chunk 를 실행한다.
  * 저자는 Low-Rank Adaptation (LoRA) 을 사용하여 MolmoAct-7B-D 를 fine-tuning 하고, TraceVLA, OpenVLA, SpatialVLA, $\pi_0$-FAST, CoT-VLA, WorldVLA, ThinkAct 및 NORA-AC 와 같은 state-of-the-art generalist autoregressive policy 와 비교한다.
* **Real-world:** 저자는 single-arm 및 bimanual Franka setup 에 걸쳐 6 개 task 에 대해 MolmoAct 를 평가한다.
  * Single-arm task 는 `put_bowl_in_sink`, `wipe_table` 및 `table_bussing` 을 포함한다.
  * Bimanual task 는 `set_table`, `lift_tray` 및 `fold_towel` 을 포함한다.
  * 각 task 에 대해 50 개의 human tele-operated demonstration 을 수집하고 MolmoAct-7B-D 및 baseline model 모두를 post-training 한다.
  * Task 당 25 trial 에 걸쳐 task progress 를 평가한다. Task progress score 의 세부 사항은 Appendix D.3 에 제시한다.

이러한 setup 을 통해 task 및 embodiment 전반에 걸친 adaptation efficiency 를 포괄적으로 비교할 수 있다.

#### Evaluation Results

Tab. 2 는 LIBERO benchmark 의 평가 결과를 제시한다.

![Table 2](images/image-103.png)

* MolmoAct-7B-D 는 LIBERO benchmark 에서 평균 86.6% 의 success rate 를 달성하며, 이는 비교한 모든 방법 중 가장 높다.
* 특히 어려운 long-horizon suite 인 LIBERO-Long 에서 강력한 성능을 보이며, 해당 setting 에서 두 번째로 우수한 방법인 ThinkAct 의 성능을 6.3% 능가한다.

Fig. 5 는 real-world fine-tuning 평가 결과를 제시한다.

![Figure 5](images/image-104.png)

* Real-world 에서 MolmoAct 는 서로 다른 embodiment 에 걸쳐 효과적인 fine-tuning 및 generalization 을 입증한다.
* Fig. 5 에 나타난 바와 같이 single-arm task 의 task progression 에서 $\pi_0$-FAST 를 평균 10% 능가하고, bimanual task 에서는 22.7% 능가한다.

## 5.3 Effectiveness of MolmoAct in Out-of-Distribution Generalization

저자는 training data distribution 을 벗어난 generalization capability 를 평가하기 위해 zero-shot 및 fine-tuned regime 모두에서 simulation 및 real-world setting 에 대해 MolmoAct 를 평가한다.

* **Simulation:** 저자는 lighting, texture 및 camera viewpoint 의 변화를 통해 distribution shift 를 도입하는 SimplerEnv variant-aggregation protocol 을 따른다.
  * MolmoAct-7B-D-Pretrain 및 해당 model 의 RT-1 fine-tuned variant 를 TraceVLA, RT-1X, OpenVLA, RoboVLM, Emma-X, $\pi_0$-FAST 및 SpatialVLA 등의 state-of-the-art generalist policy 와 비교한다.
* **Real-world:** 저자는 tabletop 위에 3 개의 object 와 서로 다른 색의 plate 2 개를 배치한 multi-task setup 에서 single Franka arm 을 사용하여 MolmoAct-7B-D 를 test 한다.
  * 3 가지 task type 에 걸쳐 300 개 이상의 tele-operated demonstration 을 수집한 후, multi-task setting 에서 MolmoAct-7B-D 및 baseline 을 post-training 한다.
  * Evaluation 동안 다음 4 가지 측면에서 generalization 을 test 한다.
    * **Language Variation:** 다르게 표현된 instruction
    * **Spatial Variation:** target object position 의 변화
    * **Distractors:** 관련 없는 object 의 추가
    * **Novel Objects:** target object 를 unseen object 로 대체
  * MolmoAct-7B-D 를 $\pi_0$-FAST 및 OpenVLA 와 비교하며, task 당 3 개 variant 와 variant 당 4 trial 을 test 한다.

전체 task 의 세부 사항은 Appendix D.4 에 제시한다.

#### Evaluation Results

* **Simulation (Tab. 1):** Fine-tuned MolmoAct-7B-D-Pretrain 은 variant aggregation task 에서 72.1% 를 달성하며, 모든 baseline 을 능가하고 두 번째로 우수한 model 인 RT-2-X 를 7.8% 능가한다.
  * Variant aggregation 과 visual matching 간 성능 차이는 1% 미만이며, 이는 visual 및 distributional shift 에 대한 MolmoAct 의 robustness 를 보여준다.
* **Real-world (Fig. 6a):** MolmoAct-7B-D 는 모든 generalization axis 에서 모든 baseline 을 일관되게 능가하며, Fig. 6a 에 나타난 바와 같이 $\pi_0$-FAST 대비 task progression 에서 평균 23.3% 의 향상을 달성한다.

![Figure 6](images/image-105.png)

## 5.4 Effect of the MolmoAct Dataset on MolmoAct Performance

#### Evaluation Setups and Baselines

MolmoAct Dataset 을 사용한 mid-training 의 effectiveness 를 평가하기 위해 저자는 단순한 pick-and-place 를 넘어서는 3 개의 curated task 인 `close_lid`, `rotate_pot` 및 `pour_tea` 에 대해 real-world experiment 를 수행한다. 각 task 에 대해 50 개 demonstration 을 수집하고 다음 4 개 model 을 training 한다.
* MolmoAct-7B-D
* Mid-training 을 수행하지 않은 MolmoAct-7B-D
* $\pi_0$-FAST
* OpenVLA

이후 각 model 을 task 당 10 trial 에 걸쳐 평가한다. Task 의 세부 사항은 Appendix D.5 에 제시한다.

#### Evaluation Results

Fig. 6b 에 제시된 real-world ablation study 에 기반한 결과는 다음과 같다.
* MolmoAct-7B-D 는 3 개 task 에 걸쳐 mid-training 을 수행하지 않은 counterpart 를 평균 5.5% 능가하며, 이는 MolmoAct Dataset 에 대한 mid-training 이 약 5% 의 일관된 성능 향상을 제공함을 입증한다.
* Mid-training 을 수행하지 않더라도 MolmoAct-7B-D-Pretrain 은 $\pi_0$-FAST 및 OpenVLA 를 각각 14.8% 및 10.9% 능가한다.

## 5.5 Instruction Following of MolmoAct

저자는 다음 2 가지 setting 에서 MolmoAct 의 natural language instruction following capability 를 평가한다.
* **Simulation 에서 open-ended command 로 task 실행:** 첫 번째 setting 에 대해 저자는 Google Robot 을 사용하는 SimplerEnv 환경에서 각각 novel out-of-distribution object 를 포함하는 5 개 manipulation scenario 를 curate 한다.
  * 10 명의 participant 가 29 개의 open-ended instruction 을 제공한다 (e.g., 'Put the redbull into the bowl.').
  * 저자는 MolmoAct-7B-D-Pretrain 을 OXE dataset 에 대해 pre-training 된 SpatialVLA 및 OpenVLA 와 비교한다.
  * 각 instruction 에 대해 model 은 rollout 을 생성하며, 해당 rollout 은 head-to-head arena-style web interface 에서 평가된다.
  * Human annotator ($n=100$) 는 어떤 rollout 이 instruction 과 가장 잘 일치하는지 선택한다.
  * 저자는 1,500 개 이상의 vote 를 수집하고 이를 Elo rating 으로 변환한다 (Fig. 8 참조).
* **Language prompt 에 conditioning 하여 visual trace 생성:** 10 명의 participant 가 tabletop 및 mobile manipulation scenario 를 묘사하는 인터넷에서 수집한 30 개 image 에 대해 87 개 language prompt 를 작성한다.
  * MolmoAct-7B-D-Pretrain 을 Gemini-2.5-Flash, GPT-4o 및 trace generation 을 위해 fine-tuning 된 VLM 인 HAMSTER 와 비교하여 평가한다.
  * Participant 는 유사한 blind arena interface 에서 투표하며, 그 결과 1,000 개 이상의 vote 를 얻는다.

저자가 curate 한 manipulation scene 및 participant 가 제공한 instruction 의 세부 사항은 Appendix D.6 에 제시한다.

#### Evaluation Results

![Figure 8](images/image-107.png)

* **Simulation instruction-following task (Fig. 8):** MolmoAct-7B-D-Pretrain 은 가장 높은 Elo rating 을 달성하며, SpatialVLA 를 109 점 능가하고 OpenVLA 는 이보다 더 큰 차이로 능가한다.
  * Pairwise win rate 역시 MolmoAct-7B-D-Pretrain 이 SpatialVLA 와의 비교에서 58%, OpenVLA 와의 비교에서 81% 의 승률을 보임을 나타낸다.
  * 'Put the redbull into the bowl.' 이라는 instruction 에 대한 rollout 비교 example 은 Fig. 8 의 오른쪽에 제시된다.

![Figure 7](images/image-106.png)

* **Visual trace task (Fig. 7):** MolmoAct-7B-D-Pretrain 은 다시 모든 baseline 을 능가하며, 서로 겹치지 않는 95% confidence interval 과 함께 상당히 높은 Elo score 를 달성한다. 이는 Fig. 7 에 제시된 바와 같이 action execution 및 trace generation 모두에서 강력한 language-grounded generalization 을 입증한다.

## 5.6 Steerability of MolmoAct

#### Evaluation Setups and Baselines

저자는 특히 초기 language instruction 이 모호한 경우 MolmoAct 의 robot action steering capability 를 평가하고자 한다. 구체적으로 task execution 동안 MolmoAct 를 user 가 의도한 target 으로 guide 하는 데 서로 다른 interaction medium 이 얼마나 효과적인지 조사한다.

이를 위해 저자는 `pick_up_bowl` task 를 설정하고, 수집한 100 개 demonstration 을 사용하여 MolmoAct-7B-D 및 baseline model ($\pi_0$-FAST) 을 post-training 한다. 각 demonstration 은 Fig. 9 에 묘사된 바와 같이 깨끗한 그릇을 지정하는 instruction 과 더러운 그릇을 지정하는 instruction 이라는 2 개의 서로 다른 language instruction 으로 annotation 된다.

![Figure 9](images/image-108.png)

* Evaluation 동안 저자는 먼저 'pick up (the) bowl' 과 같은 모호한 instruction 을 제공하여 MolmoAct-7B-D 가 두 그릇 중 하나를 향하는 초기 trajectory 를 예측하도록 한다.
* 이후 다음 2 가지 steering method 를 test 한다.
  * **Visual trace sketch:** Model 이 다른 그릇을 향하도록 시각적으로 지시한다.
  * **Open-ended natural language instruction:** Participant ($N=10$) 가 ground-truth instruction 과 다른 instruction 을 interactive 하게 제공한다.
* 비교를 위해 test time 에 language instruction 을 변경하여 $\pi_0$-FAST 의 action 을 steering 하는 것도 시도한다.
* 각 model 을 15 trial 에서 평가하며, task 의 progression 에 따라 성능을 평가한다.

Setting 에 대한 추가 세부 사항은 Appendix D.7 을 참조한다.

#### Evaluation Results

저자의 experiment 에 기반하여 다음과 같은 결과를 확인한다.
* MolmoAct-7B-D 는 visual trace input 을 통해 현저히 더 steerable 하며, 75% 의 success rate 를 달성한다.
* 또한 visual trace 를 사용한 steering 은 open-ended natural language instruction 을 통한 steering 보다 33% 의 차이로 상당히 우수하다.
* 마지막으로 MolmoAct-7B-D 는 baseline model 인 $\pi_0$-FAST 와 비교하여 우수한 instruction-following capability 를 나타낸다.
  * 구체적으로 open-ended language instruction 을 사용하여 robot action 을 steering 할 때 MolmoAct 는 $\pi_0$-FAST 를 29% 라는 큰 차이로 능가하며, 이는 user command 에 대한 향상된 instruction-following capability 를 보여준다.

# 6. Related Work

## 6.1 Generalist robot manipulation policies

Robotic manipulation 의 최근 발전은 제한적인 single-task specialist 를 training 하는 것에서 수많은 scene, task 및 embodiment 에 걸친 large-scale 의 다양한 dataset 을 사용하여 학습하는 것으로 전환되었다. 이러한 변화는 training distribution 내에서 뛰어난 성능을 보일 뿐만 아니라 out-of-distribution scene, environment, language instruction 및 novel object 에 generalize 하는 policy 를 가능하게 했다.

이러한 발전의 상당 부분은 Large Language Model (LLM) 및 Vision-Language Model (VLM) 에 의해 촉진되었으며, 이는 Vision-Language-Action model (VLA) 이라는 paradigm 을 탄생시켰다. VLA 는 풍부한 semantic world knowledge 를 capture 하기 위해 large-scale web data 에 대해 VLM backbone 을 pre-train 한 후, downstream robot control 을 위해 이를 fine-tune 한다.
* 대부분의 VLA 는 유사한 backbone 을 공유하지만, flow matching, diffusion 또는 발전된 action tokenization scheme 을 사용하는 등 action head 에서는 차이가 있다.
* 일부 연구는 hierarchical design 을 채택하며, 여기서 robotics-focused VLM 은 generalization 을 향상시키기 위해 pre-trained task-specific policy 에 대한 intermediate representation 을 output 한다.

그러나 이러한 model 의 주요 bottleneck 은 종종 tele-operation 을 통해 수집되는 대량의 robotics-specific data 에 대한 높은 의존성이다. 이와 달리 MolmoAct 는 reasoning in space 를 활용하여 기존 방법이 요구하는 data 의 일부만으로도 경쟁력 있거나 더 우수한 성능을 달성하는 action reasoning model 을 training 하는 것을 목표로 한다.

## 6.2 Robot reasoning and planning with language

최근 수년 동안 많은 연구는 LLM 또는 VLM 을 robotic system 에 직접 통합하거나 이들의 reasoning output 을 policy 에 통합하는 방식으로 end-to-end robotic policy 에 high-level reasoning 을 추가하면 long-horizon task 에 대한 성능을 상당히 향상시키고 generalization 을 강화할 수 있음을 입증했다. 또 다른 연구 방향은 perception 및 reasoning 을 low-level control 과 decouple 하는 것을 추구하며, VLM 에 semantic prediction 을 수행하거나 task plan, scene graph, spatial layout 과 같은 intermediate representation 을 생성하는 역할을 부여한다. 이후 execution 은 이러한 high-level output 을 해석하여 robot action 으로 변환하는 별도의 low-level policy 또는 control module 에 의해 처리된다.

MolmoAct 의 action prediction 은 natural language 및 interactive visual reasoning-trace sketch interface 모두를 통해 steering 될 수 있다. 이러한 dual-modality control 은 explainability 를 향상시키고 model behavior 에 대한 더욱 효과적인 diagnosis 를 가능하게 한다.

RT-Trajectory, HAMSTER 및 inference-time policy steering 과 같은 선행 방법들도 policy steerability 의 형태를 제공하지만, 중요한 차이가 존재한다.
* RT-Trajectory 및 inference-time policy steering 은 robotics transformer 또는 diffusion model 의 architectural constraint 및 training regime 과 긴밀하게 결합되어 있으므로 VLM backbone 에 대한 pre-training 으로 제공되는 더 광범위한 semantic generalization 이 부족하다.
* HAMSTER 는 language-conditioned trajectory steering 을 가능하게 하지만 high-level VLM 은 2D trajectory 만 output 하며, execution 은 고정된 task set 에 대해 training 된 low-level policy 가 처리한다.
* 이와 달리 MolmoAct 는 다양한 task set 에 대해 새로운 spatial configuration, 이전에 보지 못한 object, 심지어 모호한 language instruction 에까지 steering capability 를 generalize 하며, user 에게 더욱 versatile 하고 semantically grounded 된 control interface 를 제공한다.

## 6.3 Embodied reasoning for robotic manipulation

Chain-of-thought (CoT) prompting 은 수학, programming, question answering 과 같은 다양한 domain 에 걸쳐 LLM 의 multi-step reasoning capability 를 상당히 향상시켰다. 이러한 아이디어는 multimodal CoT 를 통해 visual domain 으로도 확장되었으며, 여기서는 visual information 을 iteratively 처리하고 image 와 함께 reasoning 한다. 이러한 발전에 동기를 얻어 최근 robotics 연구는 vision-language-action (VLA) model 내의 embodied task 로 reasoning capability 를 확장하는 것을 탐구했다.

* ECoT 는 prompting 을 통해 intermediate subgoal 을 합성하고, supervised fine-tuning 을 사용하여 VLA 가 action 을 수행하기 전에 reasoning 하도록 학습시킨다.
* CoT-VLA 는 linguistic CoT 를 action prediction 이전에 생성되는 visual subgoal frame 으로 대체한다.
* RAD 는 action-free human video 를 활용하여 low-level action 을 guide 하기 위한 language-based reasoning 을 curate 한다.
* ThinkAct 는 action-aligned reinforcement learning 및 visual latent planning 을 활용하여 VLA 에서 embodied reasoning 을 real-world action prediction 과 연결한다.
* 저자의 reasoning-in-space approach 와 가장 유사한 연구는 Emma-X 및 Yang et al. 의 연구이다.
  * Emma-X 는 subtask, 예측된 future gripper state 의 2D 표현 및 3D spatial movement coordinate 형태의 reasoning data 로 OpenVLA 를 autoregressively fine-tuning 한다.
  * Yang et al. 은 depth awareness 를 가진 trajectory trace 를 포함하여 서로 다른 형태의 mid-level representation 에 집중한다. 그러나 작은 data regime 에서 diffusion policy 에 대해서만 평가했다.

그러나 ECoT, CoT-VLA, RAD 및 ThinkAct 는 reasoning 을 latent embedding, 생성된 subgoal 또는 textual description 으로 표현하므로 real-world 에 grounding 하기 어렵고 manipulation 에 필요한 precision 이 부족하다. 이들과 달리 MolmoAct 는 reasoning chain 의 모든 step 을 scene 내에 직접 grounding 한다.

전체 3D scene context 를 활용하지 않고 주로 예측된 gripper position 에 대해 reasoning 하는 Emma-X 와 비교하여, MolmoAct 는 공간에서 reasoning 을 수행하며, 여기서 각 step 은 image plane 및 3D 환경 모두에서 decoding 하고 시각화할 수 있다. 이러한 명시적인 spatial grounding 은 chain-of-thought prompting framework 내에서 explainability 를 향상시키고 action prediction 을 강화한다.

# 7. Conclusion

저자는 공간에서 reasoning 함으로써 perception, planning 및 control 을 통합하는 완전히 공개된 action reasoning model 계열인 MolmoAct 를 소개했다. Depth perception token, visual reasoning trace 및 action prediction 을 결합함으로써 MolmoAct 는 설명 가능하고 spatially coherent 한 behavior 를 생성한다. 이러한 behavior 는 직접 실행하거나 trajectory editing 을 통해 steering 할 수 있다.

Simulation 및 real-world setting 에 걸친 저자의 evaluation 은 MolmoAct 가 강력한 vision-language-action baseline 을 일관되게 능가하며, lightweight fine-tuning 을 통해 새로운 task 및 embodiment 에 효율적으로 적응하고, out-of-distribution condition 에 robust 하게 generalize 함을 입증한다.

저자는 reproducibility 를 가능하게 하고, structured reasoning 을 통해 perception 을 목적이 있는 action 으로 변환하는 foundation model 을 구축하기 위한 community-driven research 를 촉진하고자 MolmoAct Dataset 을 포함한 모든 model weight, code 및 data 를 공개한다.
