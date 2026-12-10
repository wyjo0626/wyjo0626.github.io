---
slug: OpenVLA-OFT
title: "Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success"
tags: [VLA, Foundation, OpenVLA-OFT, Fine-Tuning Recipe]
---

논문 및 이미지 출처 : <https://arxiv.org/pdf/2502.19645>

# Abstract

최근 vision-language-action model (VLA) 은 pretrained vision-language model 을 기반으로 구축되며, 다양한 robot dataset 을 활용하여 강력한 task execution, language following 능력 및 semantic generalization 을 보여준다. 이러한 성공에도 불구하고, VLA 는 새로운 robot setup 에서 어려움을 겪으며 좋은 performance 를 달성하기 위해 fine-tuning 이 필요하다. 그러나 가능한 전략이 많기 때문에 가장 효과적인 fine-tuning 방법은 명확하지 않다.

본 연구에서 저자는 OpenVLA 를 대표적인 base model 로 사용하여, 다양한 action decoding scheme, action representation 및 learning objective 와 같은 VLA adaptation 의 핵심 설계 선택지를 연구한다. 저자의 empirical analysis 는 parallel decoding, action chunking, continuous action representation 및 간단한 L1 regression 기반 learning objective 를 통합한 Optimized Fine-Tuning (OFT) recipe 의 기반이 된다. 이들을 함께 활용하여 inference efficiency, policy performance 및 model 의 input-output specification 에 대한 flexibility 를 개선한다.

저자는 이 recipe 를 구현한 OpenVLA-OFT 를 제안한다. OpenVLA-OFT 는 LIBERO simulation benchmark 에서 새로운 state-of-the-art 를 달성하며, 네 가지 task suite 에 걸쳐 OpenVLA 의 평균 success rate 를 76.5% 에서 97.1% 로 크게 향상시키는 동시에 action generation throughput 을 26 배 증가시킨다. 실제 환경 평가에서 저자의 fine-tuning recipe 는 OpenVLA 가 bimanual ALOHA robot 에서 dexterous manipulation 및 high-frequency control task 를 성공적으로 수행할 수 있게 한다. 또한 각자의 기본 recipe 를 사용해 fine-tuning 한 다른 VLA ($\pi_0$ 및 RDT-1B) 와 scratch 부터 training 한 강력한 imitation learning policy (Diffusion Policy 및 ACT) 보다 평균 success rate 에서 최대 15%p (절대 차이) 높은 성능을 달성한다.

# I. Introduction

최근 vision-language-action model (VLA) 은 low-level robotic control 을 위해 large-scale robot dataset 에서 pretrained vision-language model 을 fine-tuning 하여 구축한 robot policy 로, 다양한 robot 과 task 에 걸쳐 강력한 task performance, semantic generalization 및 language following 능력을 보여주었다. 이러한 강점에도 불구하고 새로운 robot 과 task 에 VLA 를 성공적으로 deployment 하기 위해서는 fine-tuning 이 중요하다. 그러나 설계 공간이 크기 때문에 가장 효과적인 adaptation 접근 방식이 무엇인지는 명확하지 않다. 새로운 robot setup 과 task 에 VLA 를 fine-tuning 하고자 하는 robotics 실무자는 pretraining 에 사용된 것과 동일한 training recipe (또는 그 parameter-efficient variant) 를 기본적으로 사용할 수 있다. 하지만 이러한 방식이 최상의 policy 를 산출할지는 명확하지 않으며, 기존 문헌에는 대안적인 fine-tuning 접근 방식에 대한 empirical analysis 가 제한적이다.

선행 연구에서는 VLA adaptation 전략에 대한 탐구가 시작되었으며, Kim et al. 은 LoRA 를 통한 parameter-efficient fine-tuning 을 제안한다. 그러나 이들의 autoregressive action generation 은 high-frequency control (25–50+ Hz) 에 사용하기에는 여전히 너무 느리며 (3–5 Hz), autoregressive VLA 의 LoRA 및 full fine-tuning 모두 bimanual manipulation task 에서 만족스럽지 못한 performance 를 보이는 경우가 많다. 최근 접근 방식은 더 나은 action tokenization scheme 을 통해 efficiency 를 개선하여 2–13 배의 speedup 을 달성하지만, action chunk 사이의 상당한 latency (e.g., 최근 FAST 접근 방식의 경우 750 ms) 는 high-frequency bimanual robot 에서의 real-time deployment 를 여전히 제한한다. 만족스러운 speed 와 quality 를 모두 달성하는 대안적인 VLA adaptation 접근 방식의 탐구는 아직 충분히 이루어지지 않은 연구 영역이다.

본 연구에서 저자는 대표적인 autoregressive VLA 인 OpenVLA 를 base model 로 사용하여 새로운 robot 및 task 에 VLA 를 adaptation 하기 위한 핵심 설계 결정을 연구한다. 저자는 세 가지 핵심 설계 선택지를 검토한다.

* Action decoding scheme (autoregressive vs. parallel generation)
* Action representation (discrete vs. continuous)
* Learning objective (next-token prediction vs. L1 regression vs. diffusion)

저자의 연구는 서로를 기반으로 하는 몇 가지 핵심 insight 를 제시한다.

* (1) action chunking 을 적용한 parallel decoding 은 inference efficiency 를 높일 뿐만 아니라 downstream task 의 success rate 도 개선하는 동시에 model 의 input-output specification 에 더 큰 flexibility 를 부여한다.
* (2) continuous action representation 은 discrete representation 에 비해 model quality 를 추가로 개선한다.
* (3) L1 regression objective 를 사용한 VLA fine-tuning 은 diffusion 기반 fine-tuning 과 유사한 performance 를 달성하면서 더 빠른 training convergence 및 inference speed 를 제공한다.

이러한 insight 를 기반으로 저자는 OpenVLA-OFT 를 도입한다. 이는 parallel decoding 및 action chunking, continuous action representation, L1 regression objective 를 통합하여 algorithmic simplicity 를 유지하면서 inference efficiency, task performance 및 model input-output flexibility 를 향상시키는 Optimized Fine-Tuning (OFT) recipe 의 구현체이다.

저자는 표준화된 LIBERO simulation benchmark 와 실제 bimanual ALOHA robot 의 dexterous task 모두에서 실험을 수행한다.

* LIBERO 에서 OpenVLA-OFT 는 네 가지 task suite 에 걸쳐 평균 success rate 97.1% 를 달성함으로써 새로운 state-of-the-art 를 수립한다. 이는 fine-tuning 된 OpenVLA policy (76.5%) 와 $\pi_0$ policy (94.2%) 를 모두 능가하는 동시에, 8-step action chunk 를 사용하여 action generation 에서 26 배의 speedup 을 달성한 것이다.
* 실제 ALOHA task 에 대해 저자는 language grounding 을 향상시키기 위해 FiLM 을 recipe 에 추가하고, 이렇게 확장한 recipe 를 OFT+ 로 표기한다.

![Figure 1](images/image-68.png)

* OpenVLA-OFT+ 는 옷 접기 및 사용자의 prompt 에 따라 target food item 을 manipulation 하는 것과 같은 dexterous bimanual task 를 성공적으로 수행한다 (Fig. 1 참조). 또한 fine-tuning 된 VLA ($\pi_0$ 및 RDT-1B) 와 scratch 부터 training 한 주요 imitation learning policy (Diffusion Policy 및 ACT) 보다 평균 success rate 에서 최대 15%p (절대 차이) 높은 성능을 달성한다.
* 25-timestep action chunk 를 사용하는 OpenVLA-OFT+ 는 base OpenVLA 보다 43 배 빠른 throughput 을 달성하며, 저자의 새로운 fine-tuning recipe 가 강력한 task performance 및 language following 능력을 갖춘 real-time robot control 을 가능하게 함을 보여준다.

# II. Related Work

선행 연구에서는 robot 의 능력을 향상시키기 위해 language 및 vision foundation model 을 활용하였다. 이들은 robotic policy learning 을 가속화하는 pretrained visual representation, robotics task 에서의 object localization, high-level planning 및 reasoning 에 사용되었다. 최근에는 vision-language model (VLM) 을 fine-tuning 하여 low-level robotic control action 을 직접 예측하도록 하는 연구가 이루어졌으며, 이를 통해 vision-language-action model (VLA) 이 개발되었다. 이러한 VLA 는 효과적인 language following 과 out-of-distribution test condition 및 학습 중 보지 못한 semantic concept 에 대한 generalization 을 보여주었다. 이러한 연구는 주로 model development 에 집중하는 반면, 저자는 empirical analysis 에서 얻은 insight 를 통해 각각의 설계 결정을 정당화하면서 이러한 model 을 fine-tuning 하기 위한 recipe 를 개발하는 데 집중한다.

실제 환경에서 VLA 를 deployment 하기 위한 fine-tuning 의 중요성에도 불구하고, 효과적인 fine-tuning recipe 에 대한 empirical analysis 는 여전히 제한적이다. Kim et al. 은 다양한 parameter update 전략을 연구하였고, 그 결과 LoRA fine-tuning 이 낮은 control frequency (< 10 Hz) 에서 작동하는 single-arm robot 에 대한 효과적인 adaptation 을 가능하게 함을 보여준다. 그러나 이들의 분석은 더 복잡한 control scenario 인 높은 control frequency (25–50+ Hz) 의 bimanual robot 까지 확장되지 않는다. 저자는 25 Hz controller 를 갖춘 실제 bimanual manipulator 에서 빠른 inference 및 신뢰성 있는 task execution 을 위한 VLA adaptation 설계 결정을 탐구하여 이 간극을 해결한다.

Belkhale and Sadigh 및 Pertsch et al. 의 최근 연구는 새로운 action tokenization scheme 을 통해 VLA efficiency 를 개선한다. 이들은 vector quantization 또는 discrete cosine transform 기반 compression 을 사용하여 단순한 per-dimension binning (RT-2 및 OpenVLA 에서 사용되는 방식) 보다 적은 token 으로 action chunk (action sequence) 를 표현한다. 이러한 접근 방식은 autoregressive VLA 에서 2–13 배의 speedup 을 달성하지만, 저자는 iterative generation 으로 인해 본질적으로 제한되는 autoregressive modeling 을 넘어서는 설계 결정을 탐구한다. 저자의 parallel decoding 접근 방식은 action chunking 과 결합할 경우 훨씬 더 큰 speedup 을 달성한다. 즉, 훨씬 낮은 latency (하나의 input image 를 사용하는 single-arm task 에서 0.07 ms, 세 개의 input image 를 사용하는 bimanual task 에서 0.321 ms) 로 26–43 배의 throughput 을 달성한다.

또 다른 연구 흐름에서는 diffusion 또는 flow matching 과 같은 generative approach 를 사용하여 high-frequency bimanual manipulation 을 위한 효과적인 VLA fine-tuning 을 보여준다. 이러한 diffusion 기반 VLA 는 여러 timestep 에 대한 action chunk 를 동시에 생성함으로써 autoregressive VLA 보다 더 높은 action throughput 을 달성하지만, 더 느린 training 및 inference 시 여러 denoising 또는 integration step 으로 인해 computational trade-off 가 발생한다. 또한 이러한 diffusion VLA 는 architecture, learning algorithm, vision-language fusion 접근 방식 및 input-output specification 측면에서 상당한 차이를 보이며, 어떤 설계 요소가 performance 에 가장 큰 영향을 미치는지는 명확하지 않다. 저자는 통제된 실험을 통해 더 간단한 L1 regression objective 로 fine-tuning 한 policy 가 더 복잡한 접근 방식과 동등한 task performance 를 달성하면서도 훨씬 더 높은 inference efficiency 를 달성할 수 있음을 보여준다.

마지막으로, 느린 VLA 에 더하여 별도의 빠른 low-level control policy 에 의존하는 선행 연구와 달리, 본 연구에서 저자는 별도의 controller 가 필요하지 않으면서 높은 efficiency 를 가능하게 하는 기법을 사용해 base VLA 를 end-to-end 로 fine-tuning 한다. 또한 reinforcement learning 을 통해 specialist policy 를 지속적으로 update 하기 위해 online interaction data 를 수집하는 다른 연구들과 달리, 저자는 고정된 expert task demonstration dataset 에서 offline 으로 한 번 training 하는 것만으로 높은 performance 의 policy 를 개발하는 더 간단한 imitation learning paradigm 에 집중한다.

> 번역자 주: Sec. II 원문의 latency 단위는 0.07 ms 및 0.321 ms 이지만, Tab. II 및 Tab. III 에서는 각각 약 0.07 sec 및 0.321 sec 로 제시된다. 본문은 원문 표기를 유지하였다.

# III. Preliminaries

#### Original OpenVLA formulation

저자는 OpenVLA 를 대표적인 base VLA 로 사용한다. 이는 Open X-Embodiment dataset 의 1M episode 에서 Prismatic VLM 을 fine-tuning 하여 구축한 7B-parameter manipulation policy 이다. Architecture 의 상세 사항은 Appendix A 를 참조한다.

OpenVLA 의 기존 training formulation 은 각 timestep 에 대해 7 개의 discrete robot action token 을 autoregressive 하게 예측한다.

* Position control 을 위한 3 개의 token
* Orientation control 을 위한 3 개의 token
* Gripper control 을 위한 1 개의 token

Language model 과 유사하게 cross-entropy loss 를 사용한 next-token prediction 을 learning objective 로 활용한다. 저자는 다음 몇 개의 section 에서 parallel decoding, continuous action representation, L1 regression 및 diffusion modeling 과 같은 learning objective 를 포함하는 대안적인 formulation 을 탐구한다.

#### Action chunking

선행 연구는 action chunking, i.e., 중간 replanning 없이 미래 action sequence 를 예측하고 실행하는 것이 많은 manipulation task 에서 policy 의 success rate 를 개선함을 보여주었다. 그러나 OpenVLA 의 autoregressive generation scheme 에서는 단일 timestep action 을 생성하는 데에도 NVIDIA A100 GPU 에서 0.33 초가 소요되기 때문에 action chunking 이 실용적이지 않다.

Chunk size 가 $K$ timestep 이고 action dimensionality 가 $D$ 일 때, OpenVLA 는 chunking 을 사용하지 않을 경우 단지 $D$ 번의 decoder forward pass 가 필요한 것과 달리 $KD$ 번의 sequential decoder forward pass 를 필요로 한다. 이러한 $K$ 배의 latency 증가는 기존 formulation 에서 high-frequency robot 에 대한 action chunking 을 비실용적으로 만든다. 다음 section 에서 저자는 효율적인 action chunking 을 가능하게 하는 parallel generation scheme 을 제시한다.

# IV. Studying Key VLA Fine-Tuning Design Decisions

이 section 에서 저자는 새로운 robot setup 및 task 에 VLA 를 adaptation 하기 위한 핵심 설계 결정을 먼저 설명하고, 그 구현에 대한 상세 사항을 제공한다.

## A. VLA Fine-Tuning Design Decisions

Base model 의 autoregressive training recipe 를 사용하여 VLA 를 fine-tuning 하는 기존 접근 방식은 두 가지 핵심 한계에 직면한다. 즉, high-frequency control 에 적합하지 않은 느린 inference speed (3–5 Hz) 와 bimanual manipulator 에서의 신뢰하기 어려운 task execution 이다.

이러한 문제를 해결하기 위해 저자는 VLA fine-tuning 을 위한 세 가지 핵심 설계 구성 요소를 조사한다.

![Figure 2](images/image-69.png)

* **(a) Action generation strategy (Fig. 2, left):** 저자는 sequential token-by-token processing 을 필요로 하는 autoregressive generation 과 모든 action 을 동시에 생성하고 효율적인 action chunking 을 가능하게 하는 parallel decoding 을 비교한다.
* **(b) Action representation (Fig. 2, right):** 저자는 softmax 기반 token prediction 으로 처리되는 discrete action (normalized action 을 256 개 bin 으로 discretization) 과 MLP action head 가 직접 생성하는 continuous action 을 조사한다.
  * Discrete action 의 경우 language model decoder 의 final hidden state 를 logit 으로 linearly project 하고, softmax operation 으로 처리하여 action token 에 대한 probability distribution 을 형성한다.
  * Continuous action 의 경우 별도의 action head MLP 가 final hidden state 를 normalized continuous action 으로 직접 mapping 한다.
* **(c) Learning objective (Fig. 2, right):** 저자는 discrete action 에 대한 next-token prediction, continuous action 에 대한 L1 regression, continuous action 에 대한 conditional denoising diffusion (Chi et al. 과 유사함) 을 사용하여 fine-tuning 한 policy 를 비교한다.

저자는 OpenVLA 를 base model 로 사용하여 연구를 수행하며, training dataset 이 상대적으로 작기 때문에 (pretraining 의 1M demonstration 에 비해 500 demonstration) LoRA fine-tuning 을 통해 이를 adaptation 한다.

## B. Implementing Alternative Design Components

Base OpenVLA model 은 본래 next-token prediction 을 통해 optimize 되는 discrete action token 의 autoregressive generation 을 사용한다. 저자는 기존 pretraining 은 변경하지 않은 채 fine-tuning 을 위한 대안적인 설계 결정을 구현한다. 아래에서 핵심 구현 사항을 설명하며, 더 상세한 내용은 Appendix B 에서 설명한다.

#### Parallel decoding and action chunking

Sequential token prediction 을 필요로 하는 autoregressive generation 과 달리, parallel decoding 은 model 이 단일 forward pass 에서 input embedding 을 예측된 output sequence 로 mapping 할 수 있게 한다. 저자는 model 이 empty action embedding 을 input 으로 받도록 수정하고 causal attention mask 를 bidirectional attention 으로 대체하여, decoder 가 모든 action 을 동시에 예측할 수 있게 한다. 이는 action generation 을 $D$ 번의 sequential pass 에서 단일 pass 로 줄인다. 여기서 $D$ 는 action dimensionality 이다.

Parallel decoding 은 자연스럽게 action chunking 으로 확장된다. 여러 미래 timestep 에 대한 action 을 예측하기 위해 저자는 decoder 의 input 에 추가적인 empty action embedding 을 삽입하기만 하면 되며, 이는 이후 미래 action chunk 로 mapping 된다. Chunk size 가 $K$ 일 때 model 은 한 번의 forward pass 에서 $KD$ 개의 action 을 예측하며, latency 에 대한 영향을 최소화하면서 throughput 을 $K$ 배 증가시킨다. Parallel decoding 은 이론적으로 autoregressive 접근 방식보다 expressiveness 가 낮을 수 있으나, 저자의 실험에서는 다양한 task 에 걸쳐 performance degradation 이 나타나지 않는다.

#### Continuous action representations

OpenVLA 는 본래 각각의 action dimension 을 $[-1,+1]$ 로 normalize 하고 256 개 bin 으로 균일하게 discretize 하는 discrete action token 을 사용한다. 이 접근 방식은 기반 VLM 의 architecture 를 수정할 필요가 없기 때문에 편리하지만, discretization 과정에서 fine-grained action detail 이 손실될 수 있다. 저자는 대표적인 imitation learning 접근 방식에서 가져온 두 가지 learning objective 를 통해 continuous action representation 을 연구한다.

* **L1 regression:** 먼저 Zhao et al. 과 유사하게, 저자는 decoder 의 output embedding layer 를 final decoder layer 의 hidden state 에서 continuous action value 로 직접 mapping 하는 MLP action head 로 대체하여 L1 regression 을 구현한다.
  * Model 은 예측된 action 과 ground-truth action 사이의 평균 L1 difference 를 최소화하도록 training 된다. 이를 통해 parallel decoding 의 efficiency 이점을 유지하는 동시에 action precision 을 개선할 가능성이 있다.
* **Conditional denoising diffusion:** 두 번째로 Chi et al. 에서 영감을 받아 저자는 model 이 forward diffusion 중 action sample 에 추가된 noise 를 예측하도록 학습하는 conditional denoising diffusion modeling 을 구현한다.
  * Inference 동안 policy 는 실제 action 을 생성하기 위해 reverse diffusion 을 통해 noisy action sample 을 점진적으로 denoise 한다.
  * 이 접근 방식은 잠재적으로 더 expressive 한 action modeling 을 제공하지만, inference 동안 여러 forward pass (저자의 구현에서는 50 diffusion step) 를 필요로 하므로 parallel decoding 을 사용하더라도 deployment latency 에 영향을 미친다.

#### Additional model inputs and outputs

기존 OpenVLA 는 하나의 camera view 를 처리하지만, 일부 robot setup 은 여러 viewpoint 및 추가적인 robot state information 을 포함한다. 저자는 flexible input processing pipeline 을 구현한다.

* Camera image 의 경우 OpenVLA 의 dual vision encoder 를 사용해 view 당 256 개의 patch embedding 을 추출하며, 이를 shared projector network 를 통해 language embedding space 로 projection 한다.
* Low-dimensional robot state input (e.g., joint angle 및 gripper state) 의 경우 별도의 projection network 를 사용하여 이를 하나의 추가적인 input embedding 으로 동일한 embedding space 에 mapping 한다.

모든 input embedding (visual feature, robot state 및 language token) 은 decoder 에 전달되기 전에 sequence dimension 을 따라 concatenate 된다. 이러한 unified latent representation 은 model 이 action 을 생성할 때 사용 가능한 모든 information 에 attend 할 수 있게 한다. Fig. 1 에 제시된 것과 같이 parallel decoding 및 action chunking 과 결합하면 이 architecture 는 여러 timestep 에 대한 action 을 생성하면서 풍부한 multimodal input 을 효율적으로 처리할 수 있다.

## C. Augmenting OpenVLA-OFT with FiLM for Enhanced Language Grounding

#### Challenges with language following

Wrist-mounted camera 를 포함한 여러 viewpoint 를 사용하는 ALOHA robot setup 에 deployment 할 때, 저자는 visual input 에 존재하는 spurious correlation 으로 인해 policy 가 language following 에 어려움을 겪을 수 있음을 관찰한다. Training 동안 policy 는 language instruction 에 적절하게 attend 하는 대신 action 을 예측할 때 이러한 spurious correlation 에 의존하도록 학습할 수 있으며, 이로 인해 test time 에 사용자의 command 를 제대로 따르지 못한다.

또한 language input 은 task 의 특정 시점에서만 중요할 수 있다. 예를 들어 Sec. VI 에서 논의하는 “scoop X into bowl” task 에서 숟가락을 grasp 한 이후 어떤 재료를 떠야 하는지 결정하는 시점이 이에 해당한다. 따라서 특별한 기법이 없으면 model 이 language input 에 적절히 집중하도록 training 하는 것이 특히 어려울 수 있다.

#### FiLM

Language following 을 향상시키기 위해 저자는 feature-wise linear modulation (FiLM) 을 사용한다. 이는 language embedding 을 visual representation 에 주입하여 model 이 language input 에 더 많은 attention 을 기울이게 한다. 저자는 task description 에서 얻은 language embedding $x$ 의 평균을 계산하고 이를 projection 하여 scaling vector $\gamma$ 와 shifting vector $\beta$ 를 얻는다. 이러한 vector 는 affine transformation 을 통해 visual feature $F$ 를 modulation 한다.

$$
\operatorname{FiLM}(F\mid\gamma,\beta)=\hat{F}=(1+\gamma)\odot F+\beta
$$

핵심적인 구현 사항은 vision transformer 에서 modulation 의 대상인 feature 가 무엇을 의미하는지에 대한 선택이다. 개별 patch embedding 을 modulation 할 feature 로 취급하는 것을 자연스럽게 고려할 수 있으나, 저자는 이 접근 방식이 낮은 language following performance 를 초래함을 발견한다.

대신 convolutional network 에서 FiLM 이 작동하는 방식, 즉 전체 feature map 에 scaling 및 shifting 을 적용하여 spatially-agnostic 하게 modulation 하는 방식에서 착안하여, 저자는 $\gamma$ 와 $\beta$ 의 각 element 를 모든 visual patch embedding 의 해당 hidden unit 에 적용한다. 이를 통해 $\gamma$ 와 $\beta$ 는 모든 patch embedding 에 영향을 미친다. 구체적으로 이러한 방식에서 $\gamma$ 와 $\beta$ 는 $D_{ViT}$-dimensional vector 가 된다. 여기서 $D_{ViT}$ 는 hidden dimension 의 수 (i.e., vision transformer 의 latent representation 에 포함된 각 patch embedding 의 element 수) 이다.

저자는 각 vision transformer block 의 self-attention layer 이후와 feedforward layer 이전에 FiLM 을 적용하며, 각 block 에 대해 별도의 projector 를 사용한다 (Fig. 8 참조). 추가적인 구현 세부 사항은 Appendix C 에서 제공한다. 저자는 여러 camera viewpoint 로 인해 visual input 에 spurious correlation 이 더 많이 존재하는 Sec. VI 의 ALOHA 실험에서만 FiLM 을 사용한다.

# V. Experiments: Evaluating VLA Fine-Tuning Design Decisions

이 section 에서 저자는 다음 세 가지 핵심 질문에 답하기 위한 통제된 실험을 통해 제안하는 VLA adaptation 설계 결정의 효과를 평가한다.

1. 각각의 설계 결정이 downstream task 에서 fine-tuning 된 policy 의 success rate 에 어떠한 영향을 미치는가?
2. 각각의 설계 결정이 model inference efficiency (action generation throughput 및 latency) 에 어떠한 영향을 미치는가?
3. 대안적인 fine-tuning formulation 이 model input-output specification 의 flexibility 에 어떠한 영향을 미치는가?

## A. LIBERO Experimental Setup

저자는 simulation 환경의 Franka Emika Panda arm 을 사용하는 LIBERO simulation benchmark 에서 평가를 수행한다. 이 benchmark 의 demonstration 은 camera image, robot state, task annotation 및 delta end-effector pose action 을 포함한다.

저자는 LIBERO-Spatial, LIBERO-Object, LIBERO-Goal 및 LIBERO-Long 의 네 가지 task suite 를 사용한다. 각각은 10 개 task 에 걸쳐 500 개의 expert demonstration 을 제공하며, 서로 다른 spatial layout, object, goal 및 long-horizon task 에 대한 policy generalization 을 평가한다.

![Figure 3](images/image-70.png)

Kim et al. 을 따라 저자는 unsuccessful demonstration 을 filtering 하고, 각 task suite 에서 독립적으로 LoRA 를 통해 OpenVLA 를 fine-tuning 한다.

* Non-diffusion method 의 경우 50–150K gradient step, convergence 가 더 느린 diffusion method 의 경우 100–250K gradient step 동안 training 한다. 8 개의 A100/H100 GPU 에서 64–128 의 batch size 를 사용한다.
* 50K step 마다 checkpoint 를 test 하고 각각의 run 에 대해 가장 좋은 performance 를 보고한다.
* 별도로 명시하지 않는 한, policy 는 하나의 third-person image 와 language instruction 을 input 으로 받는다.
* Action chunking 을 사용하는 method 의 경우 Diffusion Policy baseline 과 일치하도록 chunk size 를 $K=8$ 로 설정하며, replanning 하기 전에 전체 chunk 를 실행한다. 저자는 이러한 방식이 speed 와 performance 를 모두 개선함을 발견한다.
* Hyperparameter 의 상세 사항은 Appendix D 를 참조한다.

이 연구에서 저자의 주요 baseline 은 기존 fine-tuning recipe 를 사용하여 fine-tuning 한 base OpenVLA model 이다. 그러나 더욱 폭넓은 비교를 위해 저자는 Diffusion Policy, Octo, DiT Policy, Seer, MDT 및 $\pi_0$ 와 같은 기존 state-of-the-art imitation learning method 의 LIBERO 결과도 포함한다. Seer 는 추가적인 LIBERO-90 pretraining data 를 사용한다는 점에 유의한다.

## B. LIBERO Task Performance Comparisons

만족스러운 deployment 를 위해서는 robot policy 가 신뢰할 수 있는 task execution 을 보여주어야 한다. 저자는 먼저 서로 다른 VLA fine-tuning 설계 결정이 LIBERO benchmark 에서의 success rate 에 어떠한 영향을 미치는지 평가한다.

저자의 efficiency analysis (이후 논의함) 는 parallel decoding (PD) 과 action chunking (AC) 을 함께 사용하는 것이 high-frequency control (25–50+ Hz) 에 필요함을 보여준다. 특히 action dimension 의 수가 두 배인 bimanual robot 에서 더욱 그러하다. 따라서 저자는 두 기법을 함께 적용한 OpenVLA policy 를 평가하며 다음 variant 를 비교한다.

* Discrete action 을 사용하는 variant
* L1 regression 과 함께 continuous action 을 사용하는 variant
* Diffusion 과 함께 continuous action 을 사용하는 variant

Tab. I 의 결과는 다음과 같다.

![Table 1](images/image-71.png)

* Parallel decoding 및 action chunking 은 throughput 을 증가시킬 뿐만 아니라 performance 를 상당히 개선하여 autoregressive OpenVLA policy 에 비해 평균 success rate 를 14%p (절대 차이) 향상시킨다.
  * 이러한 개선은 LIBERO-Long 에서 특히 두드러지며, 이는 action chunking 이 temporal dependency 를 포착하고 compounding error 를 줄이는 데 도움을 주어 궁극적으로 더 부드럽고 신뢰할 수 있는 task execution 으로 이어짐을 시사한다.
* 추가로 저자는 continuous action variant 를 사용하는 것이 discrete action variant 에 비해 success rate 를 5%p (절대 차이) 추가로 향상시킴을 발견한다. 이는 action prediction 에서 더 높은 precision 을 얻을 수 있기 때문일 가능성이 높다.
* L1 regression 및 diffusion variant 는 유사한 performance 를 달성한다. 이는 high-capacity OpenVLA model 이 간단한 L1 regression 만으로도 multi-task action distribution 을 효과적으로 modeling 할 수 있음을 나타낸다.

## C. LIBERO Inference Efficiency Comparisons

효율적인 inference 는 high-frequency control robot 에 VLA 를 deployment 하는 데 중요하다. 저자는 이제 parallel decoding (PD), action chunking (AC) 및 continuous action representation 이 model inference speed 에 어떠한 영향을 미치는지 평가한다.

저자는 NVIDIA A100 GPU 에서 각 model variant 에 대해 100 번의 query 를 수행하여 평균 latency (하나의 robot action 또는 action chunk 를 생성하는 데 필요한 시간) 와 throughput (초당 생성되는 전체 action 수) 을 측정한다. 각각의 query 는 $224\times224$ px image 와 LIBERO language instruction 의 예시 (“pick up the alphabet soup and place it in the basket”, 알파벳 수프를 집어 바구니에 넣어라) 를 처리한다.

Tab. II 의 결과는 다음과 같다.

![Table 2](images/image-72.png)

* **Parallel decoding (PD):** Policy 의 decoder 부분에 대한 7 번의 sequential forward pass 를 단일 pass 로 대체함으로써 latency 를 줄이고 throughput 을 4 배 증가시킨다.
* **Parallel decoding 및 action chunking (PD&AC):** Action chunking ($K=8$) 을 추가하면 decoder 의 attention sequence 가 길어져 latency 가 17% 증가하지만, parallel decoding 과 결합할 경우 throughput 을 크게 개선하여 baseline OpenVLA 에 비해 26 배의 speedup 을 달성한다.
* **Continuous actions with L1 regression:** 추가적인 MLP action head 는 base model 에 비해 매우 적은 computational cost 를 추가하기 때문에 efficiency 의 차이가 거의 나타나지 않는다.
* **Continuous actions with diffusion:** 주요 diffusion variant 는 50 번의 denoising step 을 필요로 하기 때문에 (training time 에 지정한 step 수가 50 이므로) 높은 latency 를 갖는다.
  * 그러나 parallel decoding 및 action chunking 으로 인해 baseline OpenVLA 와 동일한 effective throughput 을 달성한다. 즉, action chunk 사이에 더 긴 정지 시간이 존재함에도 불구하고 50-step diffusion variant 는 기존 autoregressive variant 와 동일한 speed 로 robot episode 를 완료한다.
  * 저자는 또한 inference time 에 50 보다 적은 denoising step 을 사용하는 OpenVLA diffusion variant 를 test 한다 (DDIM sampler 에 의해 가능함). 이는 inference time 에 5–10 step 을 사용하는 state-of-the-art diffusion 및 flow matching method 와 일치한다.
  * Tab. II 에 제시된 것과 같이 이러한 configuration 은 훨씬 높은 inference efficiency 를 달성한다. 그러나 denoising step 이 적어질수록 model quality 가 저하되어 success rate 가 감소한다.

## D. Model Input-Output Flexibility

Sec. IV-B 에서 설명하고 앞선 section 의 efficiency evaluation 을 통해 검증한 것과 같이 parallel decoding 은 latency 증가를 최소화하면서 OpenVLA 가 action chunk 를 생성할 수 있게 하며, 이를 통해 model output 의 flexibility 를 향상시킨다. Parallel decoding 및 action chunking 을 통해 달성한 상당한 speedup 은 추가적인 model input 을 처리할 수 있는 여유도 제공한다.

저자는 robot proprioceptive state 및 robot wrist-mounted camera image 와 같은 추가적인 input 을 사용하여 OpenVLA 를 fine-tuning 함으로써 이를 보여준다. 이는 language model decoder 에 전달되는 visual patch embedding 의 수를 256 에서 512 로 두 배 증가시킨다.

* Tab. II 에 제시된 것과 같이 input sequence length 가 크게 증가함에도 불구하고 fine-tuning 된 OpenVLA policy 는 높은 throughput (71.4 Hz) 과 낮은 latency (0.112 sec) 를 유지한다.
* 추가적인 input 을 사용하는 이러한 policy 를 LIBERO benchmark 에서 평가한 결과, 모든 task suite 에 걸친 평균 success rate 가 추가로 향상됨을 확인할 수 있다 (Tab. I).
  * 특히 저자의 개선된 fine-tuning OpenVLA policy 는 더 large-scale pretraining 과 더 정교한 learning objective (flow matching) 를 사용하는 base model 의 이점을 누리는 가장 우수한 fine-tuning $\pi_0$ policy 조차 능가하며, Multimodal Diffusion Transformer (MDT) 및 Seer policy 도 능가한다.
  * 더 최근의 VLA 보다 적은 data 에서 pretrain 된 더 간단한 base model 을 사용하더라도, 저자는 대안적인 VLA adaptation 설계 결정이 fine-tuning 된 OpenVLA policy 로 하여금 LIBERO benchmark 에서 새로운 state-of-the-art 를 수립할 수 있게 함을 발견한다.

## E. Optimized Fine-Tuning Recipe

Task performance, inference efficiency 및 model input-output flexibility 에서 확인된 개선을 기반으로 저자는 세 가지 핵심 구성 요소를 결합한 VLA adaptation 을 위한 Optimized Fine-Tuning (OFT) recipe 를 제안한다.

1. Parallel decoding with action chunking
2. Continuous action representation
3. L1 regression objective

이러한 설계 선택지는 함께 작동하여 algorithmic simplicity 를 유지하면서 높은 frequency 에서 deployment 할 수 있는 강력한 policy 를 생성한다. 저자는 OFT recipe 를 사용하여 OpenVLA base model 에서 fine-tuning 한 policy 를 OpenVLA-OFT 로 표기한다. Sec. VI 에서는 high-frequency control robot 을 사용하여 실제 환경에서 dexterous bimanual manipulation task 에 대한 OpenVLA-OFT 의 능력을 평가한다.

## F. Additional Experiments

대안적인 fine-tuning formulation 과 추가적인 model input 및 output 이 base VLA 의 pretraining 과 fine-tuning 사이에 distribution shift 를 유발한다는 점을 고려하면, 한 가지 합리적인 질문은 base VLA 의 pretrained representation 이 유용한지, 그리고 저자가 보고한 결과에 어떠한 영향을 미치는지에 대한 것이다.

저자는 Appendix G2 에서 이 질문에 답하기 위한 ablation study 를 수행한다. OpenVLA pretraining phase 를 제거하고 기반이 되는 pretrained VLM 을 OFT recipe 를 사용하여 직접 fine-tuning 한다.

* Tab. XV 에 제시된 것과 같이 base OpenVLA 의 pretrained representation 은 실제로 robotic policy learning 에 여전히 유용하다. 이를 제거할 경우 저자의 LIBERO evaluation suite 에서 평균 success rate 가 5.2%p (절대 차이) 감소하기 때문이다.

(OpenVLA-OFT 를 더 큰 dataset 으로 scaling 하는 실험을 포함하여 다른 추가적인 실험에 대해서는 Appendix G 를 참조한다. 이는 LIBERO simulation setting 과 BridgeData V2 dataset 의 50K 개 이상의 demonstration 을 사용하는 실제 single-arm robot manipulation setting 모두를 포함한다.)

# VI. Experiments: Adapting OpenVLA to a Real-World ALOHA Robot

앞선 section 의 실험 결과는 simulation 에서 OpenVLA-OFT 의 효과를 보여주지만, 광범위한 applicability 를 보여주기 위해서는 pretraining 동안 접한 robot platform 과 상당히 다른 실제 robot platform 에서 성공적으로 deployment 하는 것이 중요하다. 따라서 저자는 high control frequency 에서 작동하는 실제 bimanual manipulation platform 인 ALOHA robot setup 에서 optimized fine-tuning recipe 의 효과를 평가한다. 저자는 OpenVLA 의 pretraining (single-arm robot data 만 포함) 동안 한 번도 접한 적 없는 새로운 dexterous manipulation task 에 대해 평가한다.

선행 연구는 autoregressive VLA 에 대한 vanilla LoRA fine-tuning 이 이러한 task 에 비실용적임을 보여주었다. 그 이유는 throughput (single-arm robot 의 경우 3–5 Hz, bimanual task 의 경우 이보다 더 낮음) 이 real-time deployment 에 필요한 25–50 Hz 에 훨씬 못 미치기 때문이다. 따라서 저자는 이 baseline 을 실험에서 제외하고 곧 논의할 더 효과적인 method 를 비교한다.

이 section 에서 저자는 Sec. IV-C 에서 설명한 것과 같이 language grounding 을 향상시키기 위해 feature-wise linear modulation (FiLM) 을 추가로 포함하는 VLA fine-tuning recipe 의 확장된 version (OFT+) 을 사용한다. 저자는 이러한 확장된 fine-tuning recipe 를 통해 구현한 OpenVLA policy 를 OpenVLA-OFT+ 로 표기한다.

## A. ALOHA Experimental Setup

ALOHA platform 은 두 개의 ViperX 300 S arm, 세 개의 camera viewpoint (하나의 top-down camera 및 두 개의 wrist-mounted camera), robot state input (14-dimensional joint angle) 으로 구성된다. 이는 25 Hz 에서 작동한다 (부드러운 robotic control 을 유지하면서 더 빠른 training 을 가능하게 하기 위해 기존 50 Hz 에서 감소시킴). Action 은 target absolute joint angle 을 나타낸다.

이 setup 은 OpenVLA 의 pretraining 과 상당히 다르다. OpenVLA 의 pretraining 은 single-arm robot data 만 포함하며, third-person camera 의 단일 camera viewpoint 를 사용하고, robot state input 이 없으며, low-frequency control (3–10 Hz) 및 relative end-effector pose action 을 사용한다. 이러한 distribution shift 는 해당 model 의 adaptation 에 어려움을 야기한다.

저자는 deformable object manipulation, long-horizon skill, tool usage 및 language-driven control 을 test 하는 네 가지 대표적인 task 를 설계한다.

* **1. “fold shorts”:** 테이블 위에 놓인 흰색 반바지를 두 번의 연속적인 bimanual fold 를 통해 접는다.
  * Training: 20 개의 demonstration
  * Evaluation: 10 번의 trial
* **2. “fold shirt”:** 여러 번의 동기화된 bimanual fold 를 통해 흰색 T-shirt 를 접으며, contact-rich long-horizon manipulation 을 test 한다.
  * Training: 30 개의 demonstration
  * Evaluation: 10 번의 trial
* **3. “scoop X into bowl”:** 왼쪽 arm 으로 그릇을 테이블 중앙으로 옮긴 후 오른쪽 arm 으로 금속 숟가락을 사용하여 지정된 재료 (“raisins”, 건포도; “almonds and green M&Ms”, 아몬드와 초록색 M&M 초콜릿; 또는 “pretzels”, 프레첼) 를 떠 담는다.
  * Training: 45 개의 demonstration (재료당 15 개)
  * Evaluation: 12 번의 trial (재료당 4 번)
* **4. “put X into pot”:** 왼쪽 arm 으로 냄비를 열고, 오른쪽 arm 으로 지정된 물체 (“green pepper”, 초록색 피망; “red pepper”, 빨간색 피망; 또는 “yellow corn”, 노란색 옥수수) 를 넣은 후 냄비를 닫는다.
  * Training: 300 개의 demonstration (object 당 100 개)
  * Evaluation: 24 번의 trial (12 번의 in-distribution trial, 12 번의 out-of-distribution trial)

저자는 OFT+ 를 사용해 각 task 에 대해 독립적으로 OpenVLA 를 50–150K gradient step 동안 fine-tuning 한다 (8 개의 A100/H100-80GB GPU 에서 total batch size 32 사용). Action chunk size 는 $K=25$ 이다. Inference time 에 저자는 다음 chunk 를 얻기 위해 model 에 다시 query 하기 전에 전체 action chunk 를 실행한다.

## B. Methods in Comparison

ALOHA task 는 control frequency, action space 및 input modality 측면에서 OpenVLA 의 pretraining platform 과 상당히 다르기 때문에 base model 인 OpenVLA 에 상당한 adaptation challenge 를 제시한다. 이러한 이유로 저자는 OpenVLA-OFT+ 를 bimanual manipulation data 에서 pretrain 되었으며 이러한 downstream task 에서 더 잘 작동할 것으로 합리적으로 기대할 수 있는 더 최근의 VLA 인 RDT-1B 및 $\pi_0$ 와 비교한다. 저자는 각 model 의 저자가 권장하는 recipe 를 사용해 fine-tuning 한 후 이들을 평가하며, 이러한 method 는 중요한 비교 대상이 된다.

추가로 computationally efficient 한 대안과의 비교를 제공하기 위해 저자는 두 가지 널리 사용되는 imitation learning baseline 인 ACT 및 Diffusion Policy 를 각 task 에 대해 scratch 부터 training 하여 평가한다.

이러한 baseline method 에서 language following 을 가능하게 하기 위해 저자는 language-conditioned implementation 을 사용한다.

* **ACT:** FiLM 을 통해 CLIP language embedding 을 처리하도록 EfficientNet-B0 를 수정한다.
* **Diffusion Policy:** DistilBERT language embedding 에 action denoising 을 conditioning 하는 DROID dataset 의 implementation 을 사용하며, bimanual control 및 여러 image input 을 지원하도록 수정한다.

## C. ALOHA Task Performance Results

저자는 네 가지 ALOHA task 에서 모든 method (ACT, Diffusion Policy, RDT-1B, $\pi_0$ 및 OpenVLA-OFT+) 를 평가한다. Fine-grained assessment 를 제공하기 위해 저자는 partial task completion 에 점수를 부여하는 사전에 정의된 rubric 을 사용한다 (상세 사항은 Appendix F 참조).

Fig. 4 는 종합 performance score 를 보여주며, Fig. 5 는 language-dependent task 에 대한 language following 능력을 구체적으로 추적한다.

![Figure 4](images/image-73.png)

![Figure 5](images/image-74.png)

#### Performance of non-VLA baselines

Scratch 부터 training 한 baseline method 는 서로 다른 수준의 성공을 보여준다.

* **ACT:** 기본적인 task 를 완료할 수 있지만 precision 이 낮은 action 을 생성하며, 전체적으로 가장 낮은 performance 를 달성한다.
* **Diffusion Policy:** 더 강력한 능력을 보여주며, 옷 접기 및 재료를 떠 담는 task 에서 RDT-1B 의 reliability 와 동등하거나 이를 능가한다.
  * 그러나 더 큰 training dataset 을 사용하는 “put X into pot” task 에서 어려움을 겪으며, 이는 VLA 기반 접근 방식에 비해 scalability 가 제한적임을 시사한다.

#### Performance of fine-tuned VLAs

Fine-tuning 된 VLA policy 는 선행 연구 결과와 일치하게 일반적으로 task execution 과 language following 모두에서 scratch 부터 training 한 baseline 보다 뛰어난 performance 를 보인다. VLA 사이에서는 저자가 서로 다른 특성을 관찰한다.

* **RDT-1B:** “Alternating Condition Injection” scheme 을 통해 좋은 language following 을 달성하지만, closed-loop feedback 을 처리하는 데 한계를 보인다.
  * Fig. 6 에 시각화된 것과 같이 “scoop X into bowl” task 에서 실수를 수정하지 못하는 경우가 많다. 예를 들어 실제 그릇을 놓치는 실수를 한 이후 존재하지 않는 그릇에 계속 재료를 붓는 경우이다. 이는 visual feedback 보다 proprioceptive state 에 지나치게 의존하고 있음을 시사한다.
* **$\pi_0$:** 반면 $\pi_0$ 는 더 부드러운 motion 과 feedback 에 대한 더 나은 reactivity 를 통해 보다 robust 한 task execution 을 보여주며, 초기 failure 로부터 성공적으로 recovery 하는 경우가 많다 (Fig. 6 참조).
  * Language following 은 RDT-1B 보다 약간 떨어지지만 $\pi_0$ 는 더 나은 전체 task completion 을 달성하여 가장 강력한 baseline 이 된다.

![Figure 6](images/image-75.png)

* **OpenVLA-OFT+:** 마지막으로 OpenVLA-OFT+ 는 task execution 및 language following 모두에서 가장 높은 performance 를 달성한다 (성공적인 task rollout 의 예시는 Fig. 7 참조).
  * Base OpenVLA model 은 single-arm data 에서만 pretrain 된 반면 RDT-1B 와 $\pi_0$ 는 상당한 bimanual dataset (각각 6K episode 및 8K 시간의 bimanual data) 에서 pretrain 되었다는 점을 고려할 때, 이는 특히 주목할 만하다.
  * 이는 downstream performance 에 대해 fine-tuning technique 이 pretraining data coverage 보다 더 중요할 수 있음을 시사한다.

![Figure 7](images/image-76.png)

#### Ablation study of FiLM

저자는 OpenVLA-OFT+ 접근 방식에서 FiLM 을 제거하고 성공적인 execution 을 위해 좋은 language grounding 을 필요로 하는 마지막 두 가지 task 에서 policy 의 language following 능력을 평가함으로써 FiLM 의 중요성을 평가한다.

* Fig. 5 에 제시된 것과 같이 두 task 모두에서 language following 이 33% 로 감소한다. 이는 올바른 instruction 을 무작위로 선택하는 것과 동일한 수준이다.
* 이는 model 이 spurious visual feature 에 overfit 되는 것을 방지하고 language input 에 적절하게 attention 을 기울이게 하는 데 FiLM 이 필수적임을 보여준다.

ALOHA robot 의 rollout video 및 모든 method 에 대한 심층적인 qualitative analysis 는 project website 를 참조한다: https://openvla-oft.github.io

## D. ALOHA Inference Efficiency Comparisons

저자는 각 method 에 대해 100 번의 query 에 걸쳐 action generation throughput 및 latency 를 측정하여 inference efficiency 를 평가한다. 저자는 Tab. III 에 결과를 보고한다.

![Table 3](images/image-77.png)

* **Original OpenVLA:** 추가적인 wrist camera input 만 포함하더라도 기존 OpenVLA formulation 은 1.8 Hz 의 throughput 및 0.543 sec 의 latency 로 낮은 efficiency 를 보인다.
* **OpenVLA-OFT+:** 반면 OpenVLA-OFT+ 는 77.9 Hz 의 throughput 을 달성한다. 다만 두 개의 추가적인 input image 를 처리해야 하므로 앞선 LIBERO 실험의 policy 에 비해 latency 는 높다.
* 다른 method 는 더 작은 architecture 로 인해 OpenVLA-OFT+ 보다 높은 throughput 을 보여준다. ACT 는 84M parameters, Diffusion Policy 는 157M, RDT-1B 는 1.2B, $\pi_0$ 는 3.3B 인 반면, OpenVLA 는 7.5B parameters 를 갖는다.
  * ACT 는 (OpenVLA-OFT+ 와 같은) L1 regression 기반 single-pass action generation 과 compact architecture 를 결합하여 가장 높은 speed 를 달성한다.
  * 또한 $\pi_0$ 는 더 큰 size 에도 불구하고 optimize 된 JAX implementation 덕분에 speed 에서 RDT-1B 와 Diffusion Policy 를 모두 능가한다 (다른 모든 method 는 PyTorch 로 구현된다).
* 주목할 만하게도 OpenVLA-OFT+ 는 RDT-1B 보다 7 배 더 큼에도 불구하고 RDT-1B (84.1 Hz) 에 근접하는 throughput (77.9 Hz) 을 달성한다. 이는 RDT-1B 와 같이 여러 denoising step 을 필요로 하는 대신 단일 forward pass 에서 action 을 생성하기 때문이다.

# VII. Discussion

VLA fine-tuning 의 설계 결정에 관한 저자의 연구는 서로 다른 구성 요소가 inference efficiency, task performance, model input-output flexibility 및 language following 능력에 어떠한 영향을 미치는지를 보여준다. 이러한 insight 는 parallel decoding, action chunking, continuous action, L1 regression 및 (선택적으로) FiLM language conditioning 을 통해 새로운 robot 및 task 에 효과적인 VLA adaptation 을 가능하게 하는 Optimized Fine-Tuning (OFT) recipe 로 이어진다.

OFT 의 성공은 OpenVLA 에서 특히 주목할 만하다. OpenVLA 는 pretraining 동안 bimanual robot 또는 multi-view image input 을 접한 적이 없음에도 불구하고 OFT 로 fine-tuning 하면 이러한 configuration 에 adaptation 할 수 있으며, pretraining 동안 bimanual manipulator 및 여러 input image 를 접한 더 최근의 diffusion 기반 VLA ($\pi_0$ 및 RDT-1B) 와 동등하거나 이를 능가할 수 있다.

이는 잘 설계된 fine-tuning recipe 가 최종 performance 에 상당한 영향을 미칠 수 있으며, 기존 VLA 를 scratch 부터 광범위하게 retraining 하지 않고도 새로운 robotic system 에 성공적으로 adaptation 할 수 있음을 보여준다.

더 나아가 저자의 결과는 OpenVLA 와 같은 high-capacity model 을 사용하는 간단한 L1 regression 기반 접근 방식이 새로운 robot 및 task 에 adaptation 하는 데 상당히 효과적임을 보여준다. 이 접근 방식은 diffusion 기반 method 에 비해 실용적인 이점을 제공한다. 더 간단한 algorithm 은 강력한 performance 를 유지하면서 더 빠른 training convergence 및 inference speed 로 이어지며, 따라서 실제 robotics application 에 특히 적합하다.

# VIII. Limitations

저자의 Optimized Fine-Tuning (OFT) recipe 는 새로운 robot 및 task 에 VLA 를 adaptation 하는 데 있어 가능성을 보여주지만, 몇 가지 중요한 질문이 남아 있다.

* **Handling multimodal demonstrations:** 저자의 실험은 task 당 일관된 전략을 갖는 특정 task 중심의 demonstration dataset 을 사용한다.
  * L1 regression 은 policy 가 demonstration action 의 median mode 를 학습하도록 유도하여 training demonstration 의 noise 를 완화하는 데 도움이 될 수 있다. 그러나 동일한 input 에 대해 유효한 action 이 여러 개 존재하는 진정한 multimodal action distribution 을 정확하게 modeling 하는 데 어려움을 겪을 수 있다. 이는 대안적인 action sequence 를 생성하는 능력이 task completion 에 도움이 되는 경우에는 이상적이지 않을 수 있다.
  * 반대로 diffusion 기반 접근 방식은 이러한 multimodality 를 더 잘 포착할 수 있지만, training data 의 suboptimal mode 에 overfit 될 위험이 있다 (이러한 미묘한 차이에 관한 논의 및 video 예시는 저자의 website 를 참조한다).
  * Multimodal demonstration 에 대한 OFT 의 효과를 이해하는 것은 여전히 중요한 향후 연구 방향이다.
* **Pretraining versus fine-tuning:** 저자의 연구는 특히 downstream task 에 대한 VLA fine-tuning 에 집중한다.
  * OFT 의 이점이 pretraining 에도 효과적으로 확장되는지, 또는 large-scale training 에는 diffusion 과 같이 더 expressive 한 algorithm 이 필요한지에 대해서는 추가적인 조사가 필요하다.
* **Inconsistent language grounding:** 저자의 ALOHA 실험은 FiLM 이 없는 OpenVLA 가 LIBERO simulation benchmark 실험에서는 그러한 문제를 보이지 않음에도 불구하고 낮은 language grounding performance 를 나타냄을 보여준다.
  * 이러한 차이의 원인이 pretraining 에서 bimanual data 가 부족했기 때문인지 아니면 다른 요인 때문인지는 명확하지 않으며, 추가적인 연구가 필요하다.
