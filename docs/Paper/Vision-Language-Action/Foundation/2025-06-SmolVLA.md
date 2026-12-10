---
slug: SmolVLA
title: "SmolVLA: A vision-language-action model for affordable and efficient robotics"
tags: [VLA, Foundation, SmolVLA, Efficient Robotics, Affordable Robots, Community Datasets]
---

논문 및 이미지 출처 : <https://arxiv.org/pdf/2506.01844>

# Abstract

Large-scale multimodal dataset 으로 pretrain 된 vision-language model (VLM) 은 풍부한 visual 및 linguistic knowledge 를 encode 하므로, robotics 를 위한 강력한 foundation 이 된다. 최근 접근법은 robotic policy 를 scratch 부터 학습하는 대신, VLM 을 natural language 기반의 perception 과 control 을 가능하게 하는 vision-language-action (VLA) model 로 adapt 한다. 그러나 기존 VLA 는 일반적으로 수십억 개의 parameters 를 갖는 매우 큰 model 이므로, 높은 training cost 와 제한적인 real-world deployability 를 초래한다. 또한 이들은 학계 및 산업계의 dataset 에 의존하며, 저비용 robotic platform 에서 community 가 수집한 data 의 가용성이 증가하고 있다는 점을 간과한다.

본 연구에서 저자는 경쟁력 있는 performance 를 유지하면서 training 및 inference cost 를 모두 크게 줄이는 작고 효율적인 community-driven VLA 인 SmolVLA 를 제시한다. SmolVLA 는 단일 GPU 에서 학습하고 consumer-grade GPU 또는 CPU 에서도 deploy 할 수 있도록 설계되었다. Responsiveness 를 더욱 개선하기 위해, 저자는 perception 및 action prediction 을 action execution 으로부터 분리하는 asynchronous inference stack 을 도입하여, chunk 단위 action generation 으로 더 높은 control rate 를 달성할 수 있도록 한다. 작은 크기에도 불구하고 SmolVLA 는 10 배 더 큰 VLA 와 유사한 performance 를 달성한다. 저자는 다양한 simulation 및 real-world robotic benchmark 에서 SmolVLA 를 평가하며, 모든 code, pretrained model 및 training data 를 공개한다.

![Figure 1](images/image-36.png)

# 1. Introduction

최근 수년간 해당 분야는 광범위한 task 를 수행할 수 있는 generalist model 인 foundation model 의 개발로 전환되어 왔다. 이러한 추세의 대표적인 예시는 large language model (LLM) 이며, natural language 를 이해하고 생성하는 능력, 복잡한 주제에 대한 reasoning, 그리고 knowledge 에 기반하는 능력에서 평균적인 인간과 유사한 performance 를 보여주었다. 따라서 text-based model 의 성공은 다른 modality 로 확장되어 multimodal vision-language model (VLM) 및 audio-language model (ALM) 에 대한 관심을 촉발했다. Modality 측면에서는 상호 보완적이지만, 이러한 multimodal foundation model 개발의 발전은 다음 두 가지에서 비롯된다.
* Transformer 와 같은 scalable architecture 의 채택.
* Internet-scale training dataset.

Digital world 에서의 놀라운 성과에도 불구하고, foundation model 의 real-world application, 특히 robotics 에서의 적용은 여전히 제한적이다. 특히 robotic policy 는 object type, position, environment 및 task 전반에 걸쳐 generalization 하는 데 여전히 어려움을 겪는다. Robot 은 새로운 주변 환경과 새로운 object 에 적응할 수 있어야 하며, 이를 위해서는 robust skill 과 세계에 대한 상식적 이해가 필요하다. 그러나 이러한 방향으로의 발전은 흔히 high-quality 이고 다양한 data 의 가용성에 의해 제한되는 것으로 보인다.

이러한 한계를 해결하기 위해 점점 더 많은 연구가 vision-language-action (VLA) model 형태의 robotics foundation model 을 탐구하기 시작했다. VLA 는 pretrained large language model 및 vision-language model 에 내재된 추상적 reasoning, world knowledge, 의사결정 skill 을 통합하도록 설계되었다. 이러한 model 은 visual observation 및 natural language instruction 과 같은 multimodal input 을 받아 이에 대응하는 robotic action 을 예측한다. 초기 결과는 generalization capability 에서 유망한 개선을 보여준다.

VLA model 은 여전히 초기 개발 단계에 있으며, LLM 및 VLM 만큼 성숙하거나 널리 채택되지는 않았다. 영향력 있는 VLA 발전의 상당 부분은 여전히 proprietary 하며, 많은 model 은 weights 만 공개하고 전체 training detail 과 핵심 방법론적 구성요소는 공개하지 않는다. 학술 benchmark 를 해결하는 데 효과적이지만, 저자는 robotics 에서 인간 수준의 capability 를 달성하려면 open-source 노력에 대한 더 강력한 참여가 필요하다고 주장한다. 특히 투명하고 재현 가능한 open-source model 및 training recipe 는 발전을 가속하고 robotics 연구 community 의 더 폭넓은 참여를 촉진하는 데 중요하다. 저자는 더 넓은 community 가 접근할 수 있는 저비용의 효율적인 model 개발을 지지한다. OpenVLA 와 RT-2-X 와 같은 고무적인 노력은 open VLA system 의 실현 가능성을 보여주지만, 이들은 여전히 크고 resource-intensive 하며 고가의 robotic platform 에 의존하므로 접근성을 저해한다.

본 연구에서 저자는 작지만 우수한 capability 를 갖는 VLA model 을 특징으로 하는 open-source initiative 인 SmolVLA 를 도입하고, 재현 가능하고 효율적인 training 및 inference recipe 와 함께 공개한다. 저자의 contribution 은 다음과 같다.
* **Lightweight architecture:** 저자는 consumer-grade GPU 에서의 training 과 CPU 에서의 deployment 에 최적화된 작고 효율적인 vision-language agent 인 SmolVLA 를 제시한다. 주요 설계 선택은 다음과 같다.
  * VLM 의 layer 를 skip 한다.
  * 최소한의 visual token 을 사용한다.
  * 작은 pretrained VLM 을 활용한다.
  * Self-attention layer 와 더 가벼운 cross-attention layer 를 교대로 배치한다.
* **Pretraining on community-driven datasets:** SmolVLA 는 전적으로 공개된 community-contributed dataset 에서 가져온 30k 미만의 episode 로 end-to-end 학습되며, 선행 연구보다 한 order of magnitude 적은 data 를 사용하면서도 strong performance 를 보여준다.
* **Asynchronous inference:** 저자는 action execution 을 observation processing 및 action prediction 으로부터 분리하여 latency 를 줄이고 빠르고 resource-efficient 한 inference 를 가능하게 하는 최적화된 asynchronous inference stack 을 도입한다.

저자는 여러 task 에 대해 simulation environment 와 real-world setting 모두에서 SmolVLA 를 평가한다. 흥미롭게도 SmolVLA 는 상당히 작은 크기에도 불구하고 훨씬 더 큰 VLA model 의 performance 와 동등하거나 이를 능가한다.

# 2. Related work

#### Vision-language models (VLMs).

VLM 은 visual 및 textual modality 를 모두 처리하도록 설계되며, 가장 일반적으로 image 와 text 를 모두 input 으로 받아 visual context 에 condition 된 text 를 생성한다. VLM 의 최근 발전은 LLM 의 성공에 의해 이루어졌으며, 많은 접근법이 pretrained LLM 을 기반으로 구축되고 유사한 training paradigm 을 채택한다.
* 일반적으로 VLM 은 pretrained vision encoder 와 pretrained LLM 을 통합하여 구성된다.
  * 이후 training 은 여러 multimodal stage 에 걸쳐 진행되며, image-caption dataset 및 interleaved vision-language corpus 에 대한 large-scale pretraining 으로 시작하고, 이후 instruction-tuning dataset 에 대한 supervised fine-tuning stage 가 이어진다.
* 다른 연구들은 pretrained vision encoder 에 의존하지 않는 것의 이점을 보여주었으며, 또 다른 연구들은 image 와 text 를 모두 discrete token 으로 표현하는 더욱 통합된 architecture 를 개발하여, 단일 model 이 multimodal token sequence 를 처리할 수 있도록 하는 것을 목표로 한다.
* Efficiency 역시 VLM 연구의 핵심 관심사가 되었다. 여러 연구는 다음과 같은 방법으로 training cost 를 줄이는 것을 목표로 한다.
  * 더 작고 다양한 dataset 을 사용한다.
  * 더 작은 규모의 model 을 학습한다.
  * 소수의 parameters 만 tuning 하여 pretrained unimodal model 을 adapt 한다.

대부분의 VLM 연구가 image 및 text modality 에 초점을 맞추지만, 최근 연구는 유사한 기법을 확장하여 video 및 audio 와 같은 추가적인 modality 를 통합할 수 있음을 보여주었다.

#### Vision-language-action models (VLAs).

Robotics 연구에서 관심이 증가하고 있는 분야는 다양한 task 를 수행하고 서로 다른 environment 및 robot embodiment 에 걸쳐 generalization 할 수 있는 generalist policy 의 개발이다. 이러한 방향의 대표적인 전략은 다음 input 을 처리하여 control action 을 output 할 수 있는 VLA model 을 활용하는 것이다.
* Natural language 로 주어진 task instruction.
* Visual observation (e.g., camera stream 에서 얻은 image).
* Proprioceptive input.

* Octo 및 RT-1 과 같은 초기 연구는 large-scale robotic demonstration dataset 으로 transformer-based model 을 scratch 부터 학습했다.
* Performance 와 generalization 을 모두 개선하기 위해 RT-2 는 pretrained VLM 을 활용하고 robotics-specific data 에 대해 추가로 학습했다.
* 개방성과 재현성을 촉진하기 위한 노력으로, OpenVLA 는 공개된 data 에서 discrete action token 을 생성하도록 학습된 7B-parameter VLA 를 공개했다.
* Action tokenization 은 continuous control 에 한계를 야기하므로, $\pi_0$ 및 DexVLA 는 continuous action generation 을 위해 diffusion-based decoder 를 사용할 것을 제안했다.
  * 이와 관련하여 Black et al. 과 Wen et al. 은 모두 pretrained VLM 인 RDT-1B 를 adapt 하고 robotic demonstration 에서 직접 학습되는 action expert 라는 대규모 diffusion component 를 도입하는 것을 제안한다.
* 최근 Pertsch et al. 은 새로운 action tokenizer 를 사용하는 fully autoregressive 접근법을 제안했으며, 기존 binning method 보다 개선되었지만 여전히 느린 autoregressive inference 문제를 겪는다.
* VLA 의 efficiency 를 개선하기 위한 노력으로 TinyVLA 는 1B 미만의 lightweight model 을 multimodal data 로 scratch 부터 학습하고 이후 robotics dataset 으로 fine-tune 했으나, robotics data 에 대한 large-scale pretraining 의 부재는 더욱 폭넓은 generalization capability 를 저해한다.

SmolVLA 는 이러한 노력의 대부분과 유사한 목표를 공유하며, 높은 performance 를 보이는 동시에 training 과 inference 측면에서 매우 효율적인 open-source model 을 개발하고 공개하는 것을 목표로 한다.

# 3. SmolVLA: small, efficient and capable

#### Overview.

SmolVLA 는 작은 pretrained VLM 과 flow matching 으로 학습된 action expert 로 구성된 lightweight VLA 이다. 여러 image 와 task 를 설명하는 language instruction 이 주어지면, model 은 action chunk 를 output 한다. 먼저 community 에서 수집한 dataset 에서 imitation learning 으로 pretrain 된 후, real-world 및 simulation environment 모두에서 평가된다. Pretraining data 는 다양한 task 와 behavior 를 포괄하도록 구성되어, model 이 서로 다른 setting 으로 transfer 할 수 있는 generalizable physical skill 을 학습하도록 한다. Inference 시 저자는 action execution 을 perception 및 prediction 으로부터 분리하는 asynchronous execution stack 을 도입하여 더 빠르고 responsive 한 control 을 가능하게 한다.

## 3.1 Model architecture

SmolVLA 는 두 가지 주요 component 로 구성된다.
* Perception 을 담당하는 pretrained VLM.
* Action 을 수행하도록 학습된 action expert.

VLM 은 state input 을 처리하여 action expert 를 condition 하는 feature 를 생성하며, action expert 는 다시 VLM 에 입력되는 state 를 변화시키는 action 을 생성하므로 두 component 는 서로 연결되어 있다. 구체적으로 VLM 은 여러 RGB camera 의 image 를 포함하는 sensorimotor state 와 task 를 설명하는 language instruction 을 처리한다. 이후 VLM 은 action expert 에 직접 입력되는 feature 를 output 하며, action expert 는 최종 continuous action 을 output 한다.

#### Vision-language model (VLM).

저자는 robot 의 environment 를 perceive 하기 위한 주요 backbone 으로 pretrained VLM 을 활용한다. 다양한 multimodal data 에서 pretrain 된 VLM 은 풍부한 world knowledge 를 포착한다. Efficiency 와 접근성을 보장하기 위해 저자는 multi-image 및 video input 에 최적화된 효율적인 model 인 SmolVLM-2 를 선택한다. SmolVLM-2 는 SmolLM2 language decoder 를 위한 visual feature 를 encode 하기 위해 SigLIP 을 사용한다.
* SmolVLA 에서 VLM component 는 vision encoder 를 사용하여 image sequence 를 처리하며, efficiency 를 위해 token-shuffling 기법으로 token 수를 줄인다.
* Language instruction 은 text token 으로 tokenize 된다.
* Sensorimotor state 는 language model 의 token dimension 에 맞도록 linear layer 를 통해 단일 token 으로 project 된다.
* 마지막으로 visual, language 및 state token 은 concatenate 되어 language decoder 로 전달된다.
* 이후 decoder layer 를 통해 얻은 결과 feature 는 action expert 를 condition 하는 데 사용된다.

#### State, action, and feature projectors.

저자는 SmolVLA 내부의 여러 지점에서 linear projection layer 를 사용한다. 구체적으로 다음을 위해 linear projection layer 를 사용한다.
* State 를 VLM dimension 에 맞도록 project 한다.
* Action 을 action expert dimension 에 맞도록 project 한다.
* VLM feature 를 action expert dimension 에 align 되도록 adapt 한다.

#### Visual tokens reduction.

High-resolution image 는 VLM performance 에 중요하다는 것이 입증되었지만 inference cost 를 증가시킨다. Efficiency 를 보장하기 위해 SmolVLM-2 는 global image 에 추가하여 동일한 image 의 여러 crop 을 처리하는 널리 사용되는 기법인 image tiling 으로 학습된다. 그러나 더 빠른 inference 를 위해 저자는 tiling 을 사용하지 않는다. 저자는 global image 만을 사용하고 이에 더해 pixel shuffle operation 을 적용하여 visual token 을 frame 당 64 개로 제한한다.

#### Faster inference through layer skipping.

더 빠른 inference 를 달성하기 위해 저자는 VLM 의 computation 을 skip 한다. 선행 연구는 pretrained model 에서 유의미한 performance degradation 없이 layer 를 skip 할 수 있음을 입증했다. 최근 연구들은 downstream task 에 가장 적합한 feature 가 반드시 VLM 의 마지막 layer 에서 얻어지는 것은 아님을 보여주었다. 따라서 마지막 layer 의 feature 를 사용하는 대신, 저자의 action expert 는 지정된 layer $N$ 까지의 모든 feature 에 접근할 수 있다. 실제로 저자는 $N$ 을 전체 layer 의 절반 ($N=L/2$) 으로 설정하면 speed 와 performance 사이의 좋은 trade-off 를 제공하고, LLM 및 action expert 의 computational cost 를 효과적으로 절반으로 줄인다는 것을 발견했다.

#### Flow matching action expert.

Action expert $v_\theta$ 는 VLM feature 로부터 action chunk $A_t=(a_t,\ldots,a_{t+n})$ 를 예측하도록 학습된다. 선행 연구와 마찬가지로 저자의 $v_\theta$ 구현은 transformer architecture 에 기반한다. 기존 VLA architecture 와 달리 저자는 cross-attention 및 self-attention layer 를 교대로 배치하여 conditional Flow Matching Transformer 를 $v_\theta$ 로 사용한다. Action expert 는 다음과 같이 정의되는 objective 를 사용하여 학습된다.

$$
L^\tau(\theta)=\mathbb{E}_{p(A_t\mid o_t),q(A_t^\tau\mid A_t)}\left[\left\|v_\theta(A_t^\tau,o_t)-u(A_t^\tau\mid A_t)\right\|^2\right],
$$

* 여기서 $o_t$ 는 observation $o_t$ 로부터 VLM 의 $N$ 번째 layer 에서 추출된 VLM feature 를 나타낸다.
* $A_t^\tau=\tau A_t+(1-\tau)\epsilon$ 이며, $\epsilon\sim\mathcal{N}(0,I)$ 이다.
* 구체적으로 $v_\theta$ 는 VLM feature 와 noisy action $A_t^\tau$ 로부터 vector field $u(A_t^\tau\mid A_t)=\epsilon-A_t$ 를 output 하도록 학습된다.
* Black et al. 과 마찬가지로 저자는 Beta distribution 에서 $\tau$ 를 sampling 한다.
* Inference efficiency 를 개선하기 위해 저자는 $v_\theta$ 에 대해 감소된 hidden size 인 $0.75\times d$ 를 사용하며, 여기서 $d$ 는 VLM 의 hidden dimension 이다.

#### Interleaved cross and causal self-attention layers.

Action expert $v_\theta$ 는 VLM feature 에 condition 된 action chunk 를 생성하며, SmolVLA 에서 VLM 과 action expert 사이의 interaction 은 attention mechanism 을 통해 이루어진다.
* Self-attention (SA) 또는 cross-attention (CA) 에만 의존하는 선행 연구와 달리, 저자는 각 block 이 CA 또는 SA layer 중 하나를 포함하는 interleaved 접근법을 사용한다.
  * 이러한 설계는 각 decoder block 이 일반적으로 SA 및 CA layer 를 모두 포함하는 표준 VLM architecture 와도 다르다.
* Action expert 의 forward pass 내에서 action 과 VLM feature 사이의 interaction 은 token 을 query, key 및 value 로 project 하는 attention 을 통해 수행된다.
  * 저자의 setup 에서 CA layer 는 VLM 의 key 와 value 에 cross-attend 하며, SA layer 는 $v_\theta$ 내의 action token 이 서로 attend 할 수 있도록 한다.
  * 저자는 SA layer 에 causal attention mask 를 적용하여 각 action token 이 chunk 내의 이전 token 에만 attend 할 수 있도록 하고, 미래 action 에 대한 dependency 를 방지한다.
* 실험적으로 저자는 CA 및 SA layer 를 교대로 배치하는 것이 더 높은 success rate 와 더 빠른 inference 를 제공한다는 것을 발견했다.
  * 특히 self-attention 이 더 부드러운 action chunk $A$ 에 기여한다는 것을 발견했으며, 이는 real robot 에서 평가할 때 특히 뚜렷하다.

## 3.2 Pretraining data collected by the community

Robotics 에서 large-scale pretraining 에 이용 가능한 data 는 vision 과 language 의 최근 breakthrough 를 이끌어낸 data 보다 여전히 여러 order of magnitude 작다. 예를 들어 natural language foundation model 은 통일된 text-based interface 와 대규모 internet data 로부터 이점을 얻을 수 있는 반면, robotics dataset 의 통합 및 scaling up 은 다음 이유로 복잡한 것으로 보인다.
* Dataset 간의 차이.
* Data collection 을 위한 human expert 의 teleoperation 에 대한 의존.

또한 robot morphology, sensor, actuation mode, control frequency 및 data format 의 높은 heterogeneity 는 Bjorck et al. 이 "data island" 라고 부르는, 통합하기 어려운 분산된 robotics dataset 을 발생시킨다.

이러한 맥락에서 low-end robotic platform 과 표준화된 robotics library 의 등장은 data heterogeneity 를 직접 완화하여 실무자에게 robotics 에 접근할 수 있는 공통의 진입점을 제공한다. 또한 개별 실무자가 수집한 open-source data contribution 은 open-source 를 통해 robot learning 을 분산하고 scale up 하려는 더 큰 노력의 일부로서, 학술 연구실에서 가정에 이르기까지 다양한 real-world setting 에서 수집된 community dataset 을 더 넓은 robotics community 에 제공한다.

표준화된 protocol 을 따르는 학술 dataset 과 달리 community dataset 은 자연스럽게 다양한 robot embodiment, control scheme, camera perspective 및 task 에 걸쳐 있다. 또한 community dataset 은 noisy demonstration, heterogeneous environment 및 다양한 object interaction 을 통해 real-world complexity 를 반영하므로 pretraining data 로서 가치가 있다. 본 연구에서 저자는 Hugging Face 에서 얻은 community dataset 중 embodiment type, episode count, 전반적인 data quality 및 frame coverage 에 따라 filtering 한 481 개의 subset 을 선택했다 (Tab. 1).

![Table 1](images/image-37.png)

#### Task annotation with VLM.

Community-contributed dataset 에 의존하면 표준화 문제가 수반된다. 특히 저자는 주어진 dataset 에서 robot 이 수행해야 할 behavior 의 natural language description 인 task annotation 에 상당한 noise 가 있음을 관찰했다.
* 여러 dataset 에는 `task desc` 와 같은 모호한 placeholder, `Hold` 또는 `Up` 과 같은 지나치게 모호한 command 가 포함되거나 instruction 자체가 전혀 없었다는 점이 중요하다.
* Annotation quality 를 개선하기 위해 저자는 off-the-shelf VLM (Qwen2.5-VL-3B-Instruct) 을 사용하여 간결한 task description 을 자동 생성했다.
  * 각 dataset 에서 대표 frame 을 sampling 하여 원래 instruction 과 함께 제공했다.
  * Model 에 behavior 를 요약하는 짧고 action-oriented 한 문장을 생성하도록 prompt 했다.
  * 전체 prompt 는 Appendix A.1 에 제시되어 있다.

#### Camera viewpoint normalization.

Community dataset 사용에서 발생하는 또 다른 문제는 camera naming convention 의 높은 variability 이다. 예를 들어 dataset 에서 `images.laptop` 은 특정 dataset 에 따라 top, side 또는 wrist-mounted view 를 가리킬 수 있다. 저자는 이러한 불일치가 pretraining 에 악영향을 주며, 이 data regime 에서는 일관된 camera ordering 이 상당히 유익하다는 것을 발견했다.
* 이러한 표준화 문제를 해결하기 위해 저자는 top, wrist 및 side perspective 를 우선하여 각 camera 를 표준화된 view type 에 수동으로 mapping 하고, 각각 `OBS_IMAGE_1`, `OBS_IMAGE_2`, `OBS_IMAGE_3` 으로 이름을 변경했다.
* 추가 view 를 갖는 dataset 의 경우 순서는 유지했지만, 사용되지 않는 view 는 training 중 제외했다.
* 향후 연구는 VLM 을 사용하여 이러한 과정을 자동화하거나 표준화된 data collection guideline 을 제안하거나 채택할 수 있다.

## 3.3 Asynchronous inference

현대의 visuomotor policy 는 action chunk 를 output 한다. 즉, environment observation $o_t$ 로부터 생성되는 $\pi(o_t)=A_t$ 이며, $A_t=(a_t,a_{t+1},\ldots,a_{t+n})$ 는 action queue 에 추가되는 $n$ 개 ($n\gg1$) 의 low-level command sequence 이다. 일반적으로 robot 은 새로운 observation $o_{t+n}$ 이 다음 chunk 를 예측하기 위해 policy $\pi$ 에 전달되기 전에 전체 action chunk $A_t$ 를 실행한다. 이는 매 $n$ timestep 마다 capture 되는 observation 사이에서 open-loop inference 를 초래한다.

Zhao et al. 및 Chi et al. 을 포함한 연구들은 robot controller 가 chunk prediction $A_t\leftarrow\pi(o_t)$ 과 chunk consumption $a_t\leftarrow\mathrm{PopFront}(A_t)$ 을 interleave 하며, 모든 timestep $t$ 에서 새로운 action chunk 를 계산하고 서로 겹치는 부분에서 예측된 chunk 를 aggregate 하는 다른 전략을 채택한다. 매 timestep 의 모든 observation $o_t$ 가 처리되므로 adaptive 하지만, 이러한 접근법은 지속적으로 inference 를 실행하는 것에 의존하므로 edge deployment 와 같이 resource 가 제한된 scenario 에서는 지나치게 큰 cost 가 발생할 수 있다.

![Figure 2](images/image-38.png)

Resource 를 덜 사용하는 접근법은 새로운 action chunk 를 예측하기 전에 chunk $A$ 를 완전히 소진하는 것이며, 저자는 이러한 전략을 synchronous (sync) inference 라고 한다. 또한 sync inference 는 매 $n$ timestep 마다 computation 을 효율적으로 할당하여 control 시 평균 computational burden 을 감소시킨다. 반면 $A$ 를 계산하는 동안 robot 이 idle 상태가 되기 때문에 본질적으로 robot system 의 responsiveness 를 저해하고, observation 에 반응하지 못하는 blind lag 를 도입한다.

저자는 action chunk prediction $A$ 를 action execution $a_t\leftarrow\mathrm{PopFront}(A_t)$ 으로부터 분리하여 open-loop 로 동작하는 robot system 의 adaptiveness 부족 및 runtime lag 문제를 직접 다루며, asynchronous (async) inference stack (Algorithm 1) 을 개발한다. 이때 `RobotClient` 는 observation $o_t$ 를 `PolicyServer` 로 전송하고 inference 가 완료되면 action chunk $A_t$ 를 수신한다 (Fig. 2).
* 저자는 control loop 가 이전에 이용 가능했던 queue 를 여전히 소비하고 있는 동안 chunk prediction 을 trigger 하고, 새로운 queue 를 이용할 수 있게 될 때마다 기존 queue 와 aggregate 함으로써 execution lag 를 방지한다.
* 결과적으로 async inference 는 chunk prediction 을 위해 observation 이 처리되는 frequency 를 높임으로써 action prediction 과 action execution 사이의 loop 를 더욱 긴밀하게 만든다.
* 중요하게도 action prediction 을 action execution 으로부터 분리하는 것은 network 를 통해 robot client 로 action 을 전송하는 remote policy server 에 더 많은 computational resource 를 할당하는 것을 직접적으로 가능하게 한다. 이는 low-power robot 과 같이 resource 가 제한된 scenario 에서 매우 효과적일 수 있다.

![Algorithm 1](images/image-39.png)

#### Implementation details

Async inference 는 다음을 가능하게 한다.
* Observation 을 더 자주 capture 하여 control loop 를 긴밀하게 만들고 runtime 에서 idle gap 을 직접 제거한다.
* 일반적으로 autonomous robotic platform 에 onboard 된 resource 보다 더 강력한 computational resource 에서 inference 를 직접 실행할 수 있다.

Algorithm 측면에서 저자는 `RobotClient` 측에서 queue 에 남아 있는 action 수에 대한 threshold condition ($|A_t|/n<g$) 이 충족될 때까지 이미 이용 가능한 queue 에서 action 을 소비하여 첫 번째 목표를 달성한다. 이러한 조건이 충족되면 environment 의 새로운 observation 을 capture 하여 (remote 일 수도 있는) `PolicyServer` 로 전송한다.

Runtime 에서 중복된 server call 과 불안정한 behavior 를 방지하기 위해 observation 은 joint-space 에서 비교되며, 거의 중복되는 observation 은 제외된다. 두 observation 의 joint-space distance 가 사전에 정의된 threshold $\epsilon\in\mathbb{R}_+$ 미만인 경우 두 observation 은 near-duplicate 로 간주된다. 중요하게도 robot client 에서 이용 가능한 queue 가 결국 비게 되면, 가장 최근의 observation 은 similarity 와 관계없이 처리된다.

흥미롭게도 async inference 의 behavior 는 analytical 하게 연구할 수 있다. 먼저 $\ell$ 을 observation $o$ 를 전송한 후 action chunk $A$ 를 수신하는 데 필요한 시간을 modeling 하는 random variable 이라고 하자. 즉, 다음 세 값의 합이다.
* `RobotClient` 와 `PolicyServer` 사이에서 observation $o$ 를 전송하는 시간 $t_{C\to S}$.
* `PolicyServer` 에서의 inference latency $\ell_S$.
* `PolicyServer` 와 `RobotClient` 사이에서 $A$ 를 전송하는 시간 $t_{S\to C}$.

Independence 를 가정하면 다음과 같다.

$$
\mathbb{E}[\ell]=\mathbb{E}[t_{C\to S}]+\mathbb{E}[\ell_S]+\mathbb{E}[t_{S\to C}]
$$

Communication time 이 양방향에서 동일하고 inference latency 에 비해 무시할 수 있다고 가정하면, 이를 $\mathbb{E}[\ell]\simeq\mathbb{E}[\ell_S]$ 로 더욱 단순화할 수 있다.

두 번째로 $\Delta t$ 를 environment 의 control cycle 이라고 하자. Real-world frame rate 가 초당 30 frame 인 경우 $\Delta t=33\mathrm{ms}$ 이다. 결과적으로 runtime 에서 queue 가 소진되는 것, 즉 새로운 chunk 를 기다리며 idle 상태가 되는 것은 다음 조건에서 방지된다.

$$
g\geq\frac{\mathbb{E}[\ell_S]/\Delta t}{n}
$$

이때 queue threshold $g$ 는 `RobotClient` 가 사용할 수 있는 action 의 가용성에 관하여 중요한 역할을 한다.

Fig. 3(A) 는 세 가지 대표적인 $g$ 값에 대해 action chunk 의 크기 $|A_t|$ 가 시간에 따라 어떻게 변화하는지를 보여주며, 다음과 같은 주요 scenario 를 설명한다.

![Figure 3](images/image-40.png)

* **Sequential limit ($g=0$):** Client 는 새로운 observation 을 server 로 전달하기 전에 전체 chunk 를 소진한다.
  * 다음 chunk 를 계산하기 위해 필요한 round-trip latency 동안 queue 는 비어 있으므로 robot 은 action 을 수행할 수 없다.
  * 이는 fully sequential deployment 의 behavior 를 재현하며 평균 $\mathbb{E}[\ell_S]$ 초의 idle time 을 초래한다.
* **Asynchronous inference ($g=0.7$):** Client 가 새로운 action queue $A_t$ 를 위한 inference 를 trigger 하기 전에 queue $A_{t-1}$ 의 약 $1-g=0.3$ 비율을 소비할 수 있도록 하여 queue 가 비는 것을 방지하면서 computation 을 amortize 한다.
  * 연속된 chunk 사이의 overlap 은 $g=1$ regime 의 전체 cost 를 부담하지 않고도 modeling error 에 대한 buffer 를 제공한다.
  * 갱신된 queue $A_t$ 는 $A_{t-1}$ 과 새로 들어오는 $\tilde{A}_t$ 사이에서 겹치는 timestep 에 대해 queue 를 aggregate 하여 얻어진다.
* **Compute-intensive limit ($g=1$):** 극단적인 경우로서 Zhao et al. 및 Chi et al. 과 마찬가지로 observation 은 모든 timestep 에서 전송된다.
  * 따라서 queue 는 거의 항상 채워져 있으며, $\Delta t/\mathbb{E}[\ell_S]<1$ 로 인해 작은 톱니 모양의 변화만 발생한다.
  * 최대한 reactive 하지만, 이 setting 은 control tick 당 한 번의 forward pass 를 발생시키므로 제한된 hardware 에서는 지나치게 큰 cost 가 발생할 수 있다.
  * 중요하게도 server 가 다음 chunk 를 계산하는 동안 client 가 action 을 소비하므로, 이용 가능한 queue 는 다시 완전히 채워지지 않는다.

Fig. 3(A) 는 $g$ 에 의해 결정되는 trade-off 를 강조한다.
* 작은 값은 idle period 를 초래하는 반면, $g\approx1$ 은 높은 정확도의 model 을 가정하며 상당한 compute cost 를 지불한다.
* 실제로 $g\in(0,1)$ 을 선택하면 reactivity 와 resource budget 사이에서 균형을 맞출 수 있다.

앞서 언급한 similarity filter 가 없다면 `RobotClient` 는 매 $(1-g)n\cdot\Delta t$ 초마다 처리를 위해 observation 을 전송하고, 평균적으로 매 $(1-g)n\cdot\Delta t+\mathbb{E}[\ell_S]$ 초마다 새로운 action chunk 를 수신할 것이다. Observation similarity filter 의 존재는 이러한 processing time 을 늘리며, 거의 동일한 새로운 action chunk 가 queue 에 지속적으로 통합되어 robot 이 정체되는 것을 방지하는 역할을 한다.
* 특히 Fig. 3(B) 에서는 near-duplicate observation 이 processing pipeline 에서 filtering 되지 않는 한, 새로 들어오는 action 으로 채워지는 queue 가 나타난다.
* 명확성을 위해 Fig. 3(B) 의 빨간색 화살표는 observation similarity mechanism 이 우회되는 timestep 을 강조하며, queue 가 비게 되므로 거의 동일한 observation 이 강제로 처리된다.

# 4. Experiments

## 4.1 Experimental setup

저자는 simulation 및 real-world robotic manipulation task 모두에서 model 을 평가한다. Simulation 에서 SmolVLA 를 평가하기 위해 저자는 Meta-World 에 대한 새로운 dataset 을 수집했으며, 이는 50 개의 각 task 에 대해 50 개의 demonstration 으로 구성된다. Real-world evaluation 을 위해 저자는 SO-100 robot arm 을 사용하여 3 개의 dataset 을 수집하고 SO-101 arm 으로 1 개의 dataset 을 수집했으며, 각각 서로 다른 manipulation task 에 대응한다. 각 dataset 은 하나의 task 에 대한 demonstration 을 포함하고, 서로 다른 5 개의 starting position 각각에 대해 10 개의 trajectory 를 수집하므로 dataset 당 총 50 개의 demonstration 을 얻는다. Dataset 은 다음과 관련된 trajectory 를 기록한다. [번역자 주: 원문에서 이 문장은 “The datasets record trajectories relative to”로 끝나며 이후 내용이 누락되어 있다.] 별도로 명시되지 않는 한 SmolVLA 는 항상 multi-task setting 에서 학습된다.

#### Evaluation metrics.

저자는 모든 benchmark 에서 primary metric 으로 success rate (SR) 를 보고한다.
* Simulation-based evaluation 의 경우 SR 은 binary 이며, task 가 성공적으로 완료되면 1, 그렇지 않으면 0 으로 설정된다.
* Real-world evaluation 의 경우 각 task 를 subtask 로 분해하여 더 fine-grained 한 scoring 접근법을 채택한다.
  * 예를 들어 Pick-and-Place task 에서 cube 를 성공적으로 집으면 0.5 점을 부여하고, target container 에 올바르게 배치하면 추가로 0.5 점을 부여한다.

#### Simulated environments.

저자는 두 가지 확립된 multi-task simulation benchmark 인 LIBERO 및 Meta-World 에서 SmolVLA 를 평가한다.
* **LIBERO:** Spatial, Object, Goal 및 Long 의 네 가지 category 에 걸쳐 다양한 visuomotor skill 을 평가하며, category 당 10 개의 task (총 40 개) 로 구성된다.
  * 저자는 모든 task 를 포괄하는 1,693 개의 episode 로 구성된 dataset 을 사용하고, task 당 10 번의 trial 을 수행하여 binary completion criterion 에 기반한 평균 success rate 를 보고한다.
* **Meta-World:** Easy, Medium, Hard 및 Very Hard 의 다양한 난이도를 가진 50 개의 task 에 걸쳐 generalization 을 평가한다.
  * 저자는 2,500 개의 episode (task 당 50 개) 로 구성된 dataset 을 사용하고 LIBERO 에 사용한 evaluation protocol 을 동일하게 적용한다. 즉, task 당 10 번의 trial 을 수행하며, task 가 완전히 완료된 경우에만 trial 에 1 점을 부여한다.

#### Real-world tasks.

저자는 real-world setting 에서 4 개의 dataset 으로 SmolVLA 를 평가했으며, 이를 Hugging Face 에 open-source 로 공개한다 (Fig. 4). 특히 저자는 SO100 robot 의 real-world pick-and-place capability, stacking capability 및 sorting capability 를 benchmark 하고, SO101 platform 의 real-world pick-and-place capability 도 함께 평가한다. 중요하게도 SmolVLA 는 SO101 에서 기록된 어떠한 dataset 으로도 pretrain 되지 않았다.

* **Pick-and-place task:** SmolVLA 에 cube 를 집어 box 안에 넣도록 instruction 을 제공한다.
  * Box 는 크기가 작으며 고정된 위치에 있는 반면, cube 의 starting position 은 5 가지 서로 다른 starting condition 에 걸쳐 변화한다.
  * 저자는 fine-grained score 를 사용하여 task completion 을 평가하며, cube 를 성공적으로 grasp 하면 0.5 점, 이를 box 안에 성공적으로 배치하면 0.5 점을 부여한다.
* **Stacking task:** SmolVLA 는 하나의 cube 를 다른 cube 위에 올려놓아야 한다.
  * 저자는 robot 에 빨간색 cube 를 집어 파란색 cube 위에 놓도록 instruction 을 제공한다.
  * 두 cube 의 초기 위치는 episode 에 따라 변화한다.
  * 저자는 fine-grained score 를 사용하여 task completion 을 평가하며, 위쪽 cube 를 성공적으로 grasp 하면 0.5 점, 이를 아래쪽 cube 위에 성공적으로 배치하면 0.5 점을 부여한다.
* **Sorting task:** 더 긴 horizon 을 갖는 sorting task 에서 SmolVLA 는 빨간색 cube 를 오른쪽 box 에 넣고 파란색 cube 를 왼쪽 box 에 넣으라는 instruction 에 따라 색상별로 cube 를 분류해야 한다.
  * Cube 는 Task 1 과 같이 5 개의 서로 다른 위치에 배치된다.
  * Variation 을 도입하기 위해 cube 의 색상을 서로 바꾸며, 색상 configuration 당 5 개의 episode 를 수집하여 위치당 10 개의 demonstration 을 얻는다.
  * Box 의 위치는 모든 demonstration 에 걸쳐 고정된다.
  * 저자는 fine-grained score 를 사용하여 task completion 을 평가하며, 어느 한 cube 를 성공적으로 grasp 하면 0.25 점, 하나의 cube-box matching 을 성공적으로 완료하면 0.25 점을 부여하므로 task 를 완료하면 총 $0.25\times4$ 점을 얻는다.

Fig. 4(A) 는 모든 task 에서 성공한 episode 의 초기 및 최종 frame 을 해당 dataset 의 Hugging Face handle 과 함께 제시한다.

![Figure 4](images/image-41.png)

SmolVLA 의 generalization 을 평가하기 위해 저자는 다른 robot embodiment 와 task 에서도 model 을 평가한다. 이 task 는 pick-and-place 와 유사하지만 cube 대신 작은 block 을 사용한다. 이 task 에서 robot 은 분홍색 Lego brick 을 투명한 box 안에 넣으라는 instruction 을 받는다. 이 task 는 특히 작은 Lego object 를 grasp 할 때 더 높은 precision 을 요구하며, box 의 투명성을 고려하면 고도화된 vision capability 도 요구된다.

## 4.2 Robots

저자는 simulation 및 real-world environment 전반에서 다양한 robotic platform 을 사용한다.
* **SO100 and SO101:** Standard Open SO-100 은 robotics 및 robot learning 연구에 대한 접근성을 높이기 위해 설계된 저비용의 3D-printable robotic arm 이다.
  * SO-100 과 이를 업데이트한 SO-101 은 모두 기본적인 manipulation task 를 위한 open-source platform 이다.
  * 각 arm 은 6 개의 degree of freedom 을 가지며 position command 로 제어되는 저비용 servo motor 를 사용한다.
  * SO101 은 더 빠른 조립을 위한 개선된 arm design 과 다른 motor 를 사용하여 더 부드럽게 움직일 수 있으며 더 높은 precision 을 요구하는 task 에 적합하다.
* **Panda:** Franka Emika Panda 는 안전하고 정밀한 manipulation 을 위해 설계된 단일 7-DoF torque-controlled robotic arm 이다.
  * High-resolution joint sensing 및 compliant control 은 이 robot 이 simulation 및 real-world setting 모두에서 learning-based manipulation task 에 적합하도록 한다.
  * 이 robot 은 LIBERO simulator 에서 사용된다.
* **Swayer:** Manipulation task 를 위해 설계된 단일 4-DoF controlled robotic arm 이다.
  * Meta-World simulator 에서 사용되며, policy 는 gripper 의 position 및 state 를 제어한다.

## 4.3 Implementation details.

저자는 real-world robotics 를 위한 PyTorch-based framework 인 LeRobot 을 사용하여 실험을 수행한다.
* Pretraining 중 저자는 모든 community dataset 에 대해 global batch size 256 으로 200,000 step 동안 학습한다.
  * 100-step warmup 이후 $10^{-4}$ 에서 시작하여 최소 $2.5\times10^{-6}$ 까지 감소하는 cosine learning rate schedule 을 사용한다.
  * AdamW optimizer 를 사용하며, $\beta_1=0.9$, $\beta_2=0.95$ 로 설정한다.
  * VLM input size 와의 일관성을 위해 image 를 $512\times512$ 로 resize 한 후 training 을 수행한다.
* VLM backbone 으로 SmolVLM-2 를 사용한다.
  * Action expert 는 $n=50$ 개의 action 으로 구성된 chunk 를 output 하도록 flow matching 으로 학습된다.
* Real-world evaluation 에서는 synchronous inference 를 수행한다. 즉, model 은 전체 action chunk 를 실행한 후에만 새로운 observation 을 sampling 한다.
* Simulation 에서는 실행된 각 action 이후 새로운 observation 을 sampling 하고 새로운 action 을 예측하는 방식으로 inference 를 수행한다.
* Inference 중 flow matching 은 10 step 으로 고정된다.
* 저자는 VLM 을 freeze 한 채 action expert module 만을 학습한다.
  * 저자의 main model 은 450M parameters 를 포함하며, 이 중 약 100M parameters 는 action expert 에 할당된다.
  * VLM 내부의 large language model (LLM) 에서 처음 16 개의 layer 만을 사용한다.
* Simulation benchmark 에 대한 fine-tuning 에서는 batch size 64 로 100,000 step 동안 학습하는 반면, real-world task 에 대해서는 200,000 step 동안 fine-tune 한다.
  * 그러나 실제로 저자는 상당한 수준의 performance 를 희생하지 않고도 훨씬 더 적은 step 수로 model 을 학습할 수 있음을 관찰한다.

작은 model 및 감소된 token 수를 유지하는 것 외에도 저자는 training efficiency 를 향상시키기 위한 여러 최적화 기법을 적용한다.
* 구체적으로 bfloat16 precision 및 PyTorch code 를 최적화된 kernel 로 JIT-compile 하는 `torch.compile()` 을 활용한다.
  * 이러한 최적화와의 호환성을 보장하기 위해 sequence length 및 batch size 를 고정하고, 완전한 batch 를 구성하지 못하는 episode 의 초과 frame 을 제외한다.
* Multi-GPU 및 multi-node training 을 위해 mixed precision 과 함께 Hugging Face 의 `accelerate` library 를 활용하여 scalable 하고 memory-efficient 한 training setup 을 제공한다.
* Pretraining 은 큰 batch size 를 수용하기 위해 4 개의 GPU 를 사용하여 수행했지만, model 의 작은 크기 덕분에 단일 GPU 에서도 쉽게 학습할 수 있다.
* 전체 project 는 약 30k GPU hours 를 소비했다.

## 4.4 Baselines

저자는 LeRobot library 에서 모두 이용 가능한 두 가지 널리 사용되는 강력한 baseline 과 model 을 비교한다.
* **$\pi_0$:** $\pi_0$ 는 action chunk prediction 을 위해 Flow Matching 과 결합된 VLM 을 활용하는 VLA 이다.
  * 총 model size 는 3.3B parameters 이며, 10,000 시간의 cross-embodiment robotics data 로 pretrain 되었다.
  * Model architecture 는 PaliGemma 에 기반하며, 3 개의 RGB image, sensorimotor state 및 language instruction 을 input 으로 받는다.
* **ACT:** ACT 는 약 80M parameters 를 포함하는 encoder-decoder transformer architecture 를 갖는 Conditional Variational Autoencoder (CVAE) policy model 이다.
  * ACT 는 ImageNet 에서 pretrain 된 ResNet vision encoder 를 사용하는 반면, CVAE 는 scratch 부터 학습된다.
  * Model 은 action chunk 를 생성하고 regression objective 를 사용하여 optimize 되며, continuous action 을 직접 예측한다.
  * Model 은 RGB image sequence 및 sensorimotor state 를 input 으로 받는다.

## 4.5 Main results

이 section 에서 저자는 real-world 및 simulation environment 모두에서 SmolVLA 의 주요 결과를 제시한다. Real-world evaluation 을 위해 SmolVLA 는 community-collected dataset 으로 pretrain 된다. $\pi_0$ 는 각각의 target dataset 으로 fine-tune 되는 반면, ACT 는 각 dataset 에서 scratch 부터 학습된다.

#### Simulation Evaluation.

Tab. 2 에서 저자는 multi-task training setup 을 사용하여 두 가지 주요 simulation benchmark 인 LIBERO 및 Meta-World 에서 SmolVLA 를 추가로 평가한다.

![Table 2](images/image-42.png)

* SmolVLA 는 LIBERO 및 Meta-World 전반에서 Octo 및 OpenVLA 와 같은 다른 VLA-based 접근법뿐만 아니라 Diffusion Policy baseline 도 능가한다.
* 저자는 또한 두 가지 $\pi_0$ variant 와 비교한다.
  * Vision-language model (PaliGemma-3B) 로부터 initialize 된 variant.
  * Robotics dataset 에서 추가로 pretrain 된 variant (해당 연구의 저자들이 공개한 weights 로부터 initialize 됨).
* Robotics data 에서 pretrain 되지 않았음에도 불구하고 SmolVLA 는 VLM-initialized $\pi_0$ 를 일관되게 능가하며, robotics-pretrained version 과도 경쟁력 있는 performance 를 보여준다.
* $\pi_0$ 와 비교하여 SmolVLA 는 training 이 약 40% 더 빠르며 memory 를 6 배 적게 소비한다는 점에 유의해야 한다.

#### Real-World Evaluation.

Tab. 3 에서 저자는 4 가지 real-world task 에서 SmolVLA 를 평가한다.

![Table 3](images/image-43.png)

* SO101 benchmark 의 경우 model 은 3 개의 dataset 을 결합하여 학습되며, task 별 success rate 와 평균 success rate 를 모두 보고한다. [번역자 주: 원문은 이 문장에서 SO101 로 표기하지만, Tab. 3 의 대상은 SO100 이다.]
* SmolVLA 는 각 task 에 대해 개별적으로 학습되는 ACT 와 parameter count 측면에서 상당히 더 큰 model 인 $\pi_0$ (약 7 배) 를 모두 능가한다.

유사하게 SO101 에서도 (Tab. 4 참조) SmolVLA 는 in-distribution 및 out-of-distribution (OOD) setting 모두에서 ACT 를 능가한다.

![Table 4](images/image-44.png)

* OOD evaluation 의 경우 Lego object 는 training 중 이전에 접하지 못한 새로운 위치에 배치된다.

#### Effect of pretraining and multitask learning.

Tab. 5 에서 저자는 real-world performance 의 차이 측면에서 community dataset 으로 SmolVLA 를 pretrain 하는 것의 영향을 추가로 평가하고, multi-task fine-tuning 이 SmolVLA 에 추가적인 이점을 제공하는지 조사한다.

![Table 5](images/image-45.png)

* 결과는 community dataset 에서의 pretraining 이 상당한 performance improvement (51.7 에서 78.3 으로) 를 가져온다는 것을 보여준다.
* 또한 multi-task fine-tuning 은 추가적인 개선을 제공하며, 이는 task 전반에 걸친 knowledge transfer 의 중요성을 강조한다.

## 4.6 Asynchronous inference

저자는 두 가지 inference mode 인 sync 및 async 에서 SmolVLA 를 평가했다.
* Sync mode 는 robotics 에서의 표준 evaluation setting 을 반영하며, policy 는 action chunk 를 예측하고 해당 chunk 가 완전히 실행된 후 다음 prediction cycle 을 시작한다.
* 반면 async mode 는 action execution 과 policy inference 를 분리하여 prediction 과 control 이 병렬로 실행될 수 있도록 한다.

#### Results.

두 inference mode 모두에 대해 저자는 success rate 및 policy speed 를 보고한다 (Fig. 5). Speed 를 평가하기 위해 Pick-Place task 를 사용한 두 가지 실험을 설계한다.
* 첫 번째 실험에서 저자는 10 번의 trial 및 5 개의 서로 다른 cube position 에 걸쳐 task 를 완료하는 데 소요되는 시간을 측정한다.
* 두 번째 실험에서는 time limit (e.g., 60 초) 을 고정하고 서로 다른 위치에서 성공적으로 집어 box 안에 배치한 cube 의 수를 센다.
* 시간 측정은 robot 이 움직이기 시작할 때 시작된다.

![Figure 5](images/image-46.png)

* Fig. 5(a) 에서 볼 수 있듯이 두 inference mode 는 3 가지 real-world task 에 걸쳐 유사한 success rate 를 달성한다.
* 그러나 asynchronous inference 는 상당한 speed advantage 를 보여준다 (Fig. 5(b)).
  * 평균적으로 asynchronous inference 는 9.7 초 만에 task 를 완료하는 반면, synchronous setting 에서는 13.75 초가 소요된다 (약 30% 더 빠름).
* 또한 fixed-time evaluation 에서 asynchronous mode 는 robot 이 19 번의 성공적인 pick-and-place cycle 을 완료할 수 있도록 하는 반면, synchronous mode 에서는 9 번만 완료한다 (Fig. 5(c)).
* Qualitative 측면에서 저자는 asynchronous inference 가 환경 변화에 대해 더 빠른 반응과 더 나은 adaptability 를 가능하게 함을 관찰한다.
  * Robot 은 object position 의 변화 및 external disturbance 에 대해 더 높은 robustness 를 보여준다.
  * 전반적으로 prediction lag 를 방지함으로써 동일한 task 를 훨씬 더 많은 횟수로 해결할 수 있다 (Fig. 5).

## 4.7 Ablation Study

저자는 최종 SmolVLA model 의 주요 설계 선택을 평가하기 위해 comprehensive ablation study 를 수행한다. 모든 ablation 은 LIBERO benchmark 에서 수행된다. 별도로 언급하지 않는 한 model 은 robotics data 에 대한 어떠한 pretraining 없이 scratch 부터 학습된다. VLM backbone 은 freeze 되며 action expert 만 scratch 부터 학습된다.

#### Cross-attention (CA) vs. self-attention (SA) between VLM and $v_\theta$.

저자는 VLM feature 가 action expert 와 어떻게 interaction 하는지를 비교하며, causal self-attention (SA), cross-attention (CA) 또는 저자가 제안하는 interleaved SA+CA setup 을 비교한다.
* SA setting 에서 action token 은 causal mask 를 사용하여 서로 attend 한다.
* CA setting 에서는 VLM feature 가 $v_\theta$ 내 attention 을 위한 key 및 value 로 작용한다.

![Table 6](images/image-47.png)

* Tab. 6 에서 볼 수 있듯이 cross-attention 은 self-attention 을 상당히 능가한다.
* 두 가지를 interleave 하면 가장 좋은 결과를 얻으며, 이는 두 mechanism 의 상호 보완적인 강점을 강조한다.

#### Causal vs. bidirectional attention on action tokens within $v_\theta$.

다음으로 저자는 action expert $v_\theta$ 내에서 action token 이 서로 어떻게 attend 해야 하는지를 조사한다. 다음 세 가지를 비교한다.
* Action token 사이에 interaction 이 없는 경우 (pure CA).
* Causal self-attention.
* Bidirectional self-attention.

![Table 7](images/image-48.png)

* Tab. 7 은 causal self-attention 이 가장 좋은 performance 를 보이는 반면, bidirectional interaction 은 performance 에 악영향을 준다는 것을 보여준다.
* 놀랍게도 interaction 이 없는 setup (CA-only) 도 경쟁력 있는 performance 를 보여주며, 이는 VLM feature 에 condition 하는 것만으로도 강력할 수 있음을 시사한다.

#### Using early LLM layers in the VLM.

VLM backbone 은 vision encoder 와 그 뒤에 이어지는 LLM 으로 구성된다. SmolVLA 의 efficiency 를 향상시키려는 동기에서, 저자는 이용 가능한 전체 $L$ 개의 LLM layer 또는 그 feature 를 사용하는 대신 처음 $N<L$ 개의 layer 에서 얻은 feature 만을 사용하는 방안을 조사한다. Training 을 시작하기 전에 VLM 의 상위 $L-N$ 개 layer 를 제거한다.

![Table 8](images/image-49.png)

* Tab. 8 에서 볼 수 있듯이 VLM layer 의 처음 절반만 사용하는 것은 performance 와 compute 사이에서 좋은 trade-off 를 제공한다.
* 또한 저자는 매 두 번째 VLM layer 를 sampling 하는 variant (Skip % 2) 를 평가한다. 이는 전체 model capacity 를 유지하면서 depth 를 절반으로 감소시킨다.
  * Tab. 8 은 매 두 번째 layer 를 skip 하는 것이 더 작은 VLM 을 학습하는 것보다 더 좋은 performance 를 보이지만, 처음 $N<L$ 개의 layer 를 직접 사용하는 것보다 낮은 performance 를 보인다는 것을 나타낸다. [번역자 주: 이 비교는 원문의 서술을 유지했으며, Tab. 8 의 일부 수치는 이 서술과 일치하지 않는다.]

#### Action Expert Capacity.

Efficiency 측면의 논거에 따라 저자는 model capacity 가 performance 에 미치는 영향을 탐구하기 위해 action expert 의 hidden dimension 을 변경하는 것을 조사한다.

![Table 9](images/image-50.png)

* VLM dimension $d$ 가 주어졌을 때, Tab. 9 는 expert 의 hidden size 를 $0.75\times d$ 로 감소시키는 것이 performance 와 efficiency 사이에서 좋은 균형을 달성함을 보여준다.

#### Regression vs. Flow Matching training objectives.

저자는 action expert $v_\theta$ 를 학습하기 위한 두 가지 learning objective 인 flow matching (저자의 default) 과 예측된 action chunk 및 ground-truth action chunk 에 대한 표준 regression L1 loss 를 비교한다.

![Table 10](images/image-51.png)

* Black et al. 및 Chi et al. 과 마찬가지로 Tab. 10 은 flow matching 이 regression 을 상당히 능가함을 보여주며, 이는 flow matching 이 복잡한 multimodal action distribution 을 modeling 하기 위한 더 나은 inductive bias 를 제공함을 시사한다.

#### States to the VLM or Action Expert?

저자는 두 가지 variant 를 비교한다.
* Sensorimotor state 를 token space 로 project 하여 VLM 에 입력하는 경우.
* Sensorimotor state 를 action expert 에 직접 전달하는 경우.

![Table 11](images/image-52.png)

* Tab. 11 은 VLM 에 state information 을 포함하는 것이 CA 및 SA variant 모두에서 상당히 더 좋은 performance 를 가져온다는 것을 나타낸다. [번역자 주: 원문의 서술을 유지했으나 Tab. 11 에서 SA 의 경우 Suffix 가 Prefix 보다 높은 평균 success rate 를 보인다.]

#### Action chunk size, $n$.

저자의 model 은 action chunk 를 예측하며, 각 chunk 는 $n$ 개의 timestep 으로 구성된다. 저자는 $n$ 을 변경하는 것이 전체 performance 에 미치는 영향을 연구한다. 더 큰 $n$ 은 robot 이 inference 시 새로운 observation 을 처리하고 다음 chunk 를 예측해야 하기 전에 더 많은 action 을 실행할 수 있도록 한다.

![Table 12](images/image-53.png)

* 그러나 Tab. 12 는 매우 작은 $n$ 과 매우 큰 $n$ 이 모두 performance 를 저하시킨다는 것을 보여준다.
* 저자는 10 에서 50 사이의 chunk size 가 robot 의 reactivity 와 efficiency 사이에서 좋은 균형을 제공한다는 것을 발견했다.

#### Number of executed actions before updating observations.

Real-world deployment 에서 inference speed 를 개선하기 위해 robot 은 새로운 observation 을 처리하기 전에 예측된 chunk 에서 여러 action 을 실행할 수 있으며, 이를 통해 현재 chunk 가 소진되기 전에 이를 덮어쓸 수 있다. 하지만 전체 chunk 를 실행하는 것은 inference 를 가속하는 동시에 환경 변화에 대한 robot 의 responsiveness 를 저하시킨다.

![Table 13](images/image-54.png)

* Tab. 13 은 observation 을 더 자주 update 하는 것이 success rate 를 크게 개선함을 보여주며, inference speed 와 control accuracy 사이의 trade-off 를 강조한다.

# 5. Discussion

저자는 consumer-grade hardware 에서 실행되고 저비용 robot 을 제어하며, 상당히 더 큰 VLA 와 경쟁할 수 있는 작고 효율적인 lightweight VLA model 인 SmolVLA 를 도입한다. SmolVLA 의 architecture 는 success rate 를 저해하지 않으면서 효율적인 training 및 inference 를 수행하도록 설계되었다.

또한 저자는 real-world manipulation task 에서 더 빠른 adaptation 및 responsiveness 를 가능하게 하는 asynchronous inference stack 을 제안한다. 이러한 inference strategy 는 model-agnostic 하며 action chunk 를 output 하는 어떠한 policy 와도 통합할 수 있다. 저자의 연구는 제안된 architecture 에 대한 철저한 ablation 및 analysis 로 뒷받침되며, 이는 실무자와 연구자들이 model architecture 를 더욱 개선하는 데 지침이 될 수 있다. 마지막으로 저자는 model, codebase, training dataset 및 robot hardware 를 open-source 로 공개하고, 완전한 재현성을 촉진하기 위한 상세한 instruction 을 제공한다.

## 5.1 Limitations

저자는 본 연구의 contribution 에 여전히 존재하는 여러 limitation 을 확인한다. 구체적으로 다음과 같다.
* **Dataset diversity and cross-embodiment training:** 저자의 pretraining 은 현재 단일 robot type (SO100) 에서 수집된 dataset 을 사용한다.
  * 저자는 model 이 서로 다른 robot 에 대해 fine-tune 될 수 있고 (Tab. 4) 기존 baseline 을 능가함을 입증했지만, 여러 robot embodiment 의 training data 를 통합하는 것이 새로운 robotic platform 으로 generalize 하는 model 의 능력을 향상시키는 데 중요할 가능성이 높다고 주장한다.
* **Dataset size and scalability:** Training 에 사용된 dataset 은 약 23k trajectory 를 포함하며, 일반적인 VLA training regime 에서 사용되는 dataset 보다 상당히 작다. 예를 들어 OpenVLA 는 약 1M trajectory 를 활용한다.
  * Dataset size 를 확장하면 model 의 performance 와 더 광범위한 task 및 environment 에 걸친 generalization 을 크게 개선할 수 있다.
* **Model size and hardware efficiency:** SmolVLA 는 0.5B 미만의 parameters 를 가지며, 이를 통해 consumer-grade hardware 에서 빠른 inference 를 수행할 수 있다.
  * 이러한 efficiency 는 유익하지만, speed 또는 접근성을 희생하지 않으면서 이러한 architecture 를 추가로 scale up 하는 방법을 탐구하는 것은 향후 연구의 중요한 방향이다.
* **Choice of VLM backbone:** 저자는 주로 document reading 및 OCR task 에서 pretrain 된 off-the-shelf VLM backbone 에 의존한다.
  * 그러나 이러한 VLM 이 real-world robotic interaction scenario 에 최적인지는 아직 명확하지 않다.
  * 향후 연구는 VLM backbone 을 robotic environment 의 특수한 요구사항에 더 잘 align 하기 위해 대안적인 또는 더욱 specialized 된 pretraining strategy 를 탐구할 수 있다.
* **Multimodal and robotics data joint training:** Robotics-specific data 와 더 광범위한 multimodal dataset 모두에 대한 shared training 을 통합하는 것은 generalization 및 instruction-following ability 를 향상시킬 잠재력을 갖는다.
  * 이러한 joint training 은 더 robust 하고 adaptable 한 VLA 를 만들 수 있다.
* **Task complexity and longer horizon:** SmolVLA 는 비교적 단순하고 short-horizon 인 task 에서 경쟁력 있는 performance 를 보이지만, 더 긴 horizon 의 문제를 해결할 수 있도록 접근법을 scale up 하는 것은 여전히 중요한 과제이다.
  * Hierarchical policy 또는 multi-level planning mechanism 을 통합하는 것은 이러한 complexity 를 해결하는 데 도움이 될 수 있다.
* **Learning paradigms: Imitation vs. Reinforcement Learning:** 저자의 현재 접근법은 주로 imitation learning 에 의존한다.
  * 그럼에도 불구하고 VLA 를 위한 reinforcement learning 기법을 탐구하는 것, 특히 복잡하거나 long-horizon 인 task 를 처리하기 위한 기법을 탐구하는 것은 상당한 performance benefit 과 더 dexterous 한 policy adaptation 을 제공할 수 있다.