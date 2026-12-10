---
slug: OpenVLA
title: "OpenVLA: An Open-Source Vision-Language-Action Model"
tags: [VLA, Foundation, OpenVLA]
---

논문 및 이미지 출처 : <https://arxiv.org/pdf/2406.09246>

# Abstract

Internet-scale vision-language data 와 다양한 robot demonstration 을 결합하여 pre-train 된 대규모 policy 는 로봇에게 새로운 skill 을 가르치는 방식을 변화시킬 잠재력이 있다. 새로운 behavior 를 scratch 부터 학습하는 대신, 이러한 vision-language-action (VLA) model 을 fine-tuning 하여 visuomotor control 을 위한 robust 하고 generalizable 한 policy 를 얻을 수 있다. 그러나 robotics 분야에서 VLA 를 광범위하게 도입하는 데에는 다음과 같은 어려움이 있었다.

* 기존 VLA 는 대부분 closed model 이며 대중이 접근하기 어렵다.
* 선행 연구에서는 VLA 도입의 핵심 요소인 새로운 task 에 대한 효율적인 fine-tuning 방법을 탐구하지 않았다.

이러한 문제를 해결하기 위해 저자는 970k 개의 다양한 실제 robot demonstration 으로 학습한 7B-parameter open-source VLA 인 OpenVLA 를 제안한다. OpenVLA 는 DINOv2 와 SigLIP 에서 얻은 pretrained feature 를 fusion 하는 visual encoder 와 Llama 2 language model 을 결합하여 구축된다. 증가한 data diversity 와 새로운 model component 의 결과로, OpenVLA 는 generalist manipulation 에서 강력한 성능을 보이며, 여러 robot embodiment 에 걸친 29 개의 task 에서 RT-2-X (55B) 와 같은 closed model 보다 7 배 적은 parameter 로 절대 task success rate 가 16.5%p 높다.

또한 저자는 OpenVLA 를 새로운 환경에 효과적으로 fine-tuning 할 수 있음을 보인다. 특히 여러 object 가 포함된 multi-task 환경에서 강력한 generalization 성능과 language grounding 능력을 보여주며, Diffusion Policy 와 같이 표현력이 높은 from-scratch imitation learning 방법보다 20.4%p 높은 성능을 달성한다. 저자는 computation efficiency 또한 탐구한다. 별도의 기여로서, 최신 low-rank adaptation 방법을 통해 consumer GPU 에서 OpenVLA 를 fine-tuning 할 수 있으며, downstream success rate 저하 없이 quantization 을 통해 효율적으로 serving 할 수 있음을 보인다. 마지막으로 저자는 Open X-Embodiment dataset 에서 large-scale VLA training 을 기본적으로 지원하는 PyTorch codebase, model checkpoint 및 fine-tuning notebook 을 공개한다.

![Figure 1](images/image.png)

# 1. Introduction

Robotic manipulation 을 위해 학습된 policy 의 주요 약점은 training data 를 넘어 generalization 하지 못한다는 점이다. 개별 skill 또는 language instruction 을 위해 학습된 기존 policy 는 object position 이나 조명과 같은 새로운 초기 조건에 대해 behavior 를 extrapolation 할 수 있지만, scene distractor 나 새로운 object 에 대한 robustness 가 부족하며 학습 중 보지 못한 task instruction 을 실행하는 데 어려움을 겪는다. 그러나 robotics 이외의 분야에서 CLIP, SigLIP, Llama 2 와 같은 기존 vision 및 language foundation model 은 Internet-scale pretraining dataset 에서 획득한 prior 로부터 이러한 종류의 generalization 뿐만 아니라 그 이상의 능력을 갖는다. Robotics 에서 이러한 규모의 pretraining 을 재현하는 것은 여전히 해결되지 않은 과제이며, 가장 큰 robot manipulation dataset 조차 100K 에서 1M 개의 example 만을 포함한다. 이러한 불균형은 하나의 기회를 시사한다. 즉, 기존 vision 및 language foundation model 을 핵심 구성 요소로 사용하여 training data 를 넘어 object, scene, task 에 generalization 할 수 있는 robotic policy 를 학습하는 것이다.

이러한 목표를 위해 기존 연구는 pretrained language model 및 vision-language model 을 robotic representation learning 에 통합하거나 task planning 및 execution 을 위한 modular system 의 구성 요소로 사용하는 방법을 탐구하였다. 최근에는 control 을 위한 vision-language-action model (VLA) 을 직접 학습하는 데 이러한 model 이 사용되었다. VLA 는 PaLI 와 같은 visually-conditioned language model (VLM) 을 robot control action 을 생성하도록 직접 fine-tuning 함으로써, pretrained vision 및 language foundation model 을 robotics 에 활용하는 직접적인 구현을 제공한다. Internet-scale data 에서 학습한 강력한 foundation model 을 기반으로 RT-2 와 같은 VLA 는 인상적인 robustness 성능과 새로운 object 및 task 에 대한 generalization 능력을 보여주며, generalist robot policy 의 새로운 기준을 수립한다. 그러나 기존 VLA 의 광범위한 사용을 방해하는 두 가지 핵심 이유가 있다.

* 현재 model 은 closed model 이므로 model architecture, training procedure 및 data mixture 에 대한 접근성이 제한된다.
* 기존 연구는 새로운 robot, environment 및 task 에 VLA 를 deployment 하고 adaptation 하기 위한 best practice 를 제공하지 않는다. 특히 consumer-grade GPU 와 같은 일반적인 hardware 에서 그러하다.

저자는 향후 연구 및 개발을 위한 풍부한 기반을 마련하려면, 기존 open-source language model 을 둘러싼 생태계와 유사하게 효과적인 fine-tuning 및 adaptation 을 지원하는 open-source generalist VLA 가 robotics 에 필요하다고 주장한다.

이를 위해 저자는 generalist robot manipulation policy 에서 새로운 state-of-the-art 를 수립하는 7B-parameter open-source VLA 인 OpenVLA 를 제안한다.[^1] OpenVLA 는 여러 granularity 에서 visual feature 를 포착하는 pretrained visually-conditioned language model backbone 으로 구성된다. 이 backbone 은 광범위한 robot embodiment, task 및 scene 을 포괄하는 Open X-Embodiment dataset 에서 얻은 970k 개의 robot manipulation trajectory 로 구성된 대규모의 다양한 dataset 으로 fine-tuning 된다.

증가한 data diversity 와 새로운 model component 의 결과로, OpenVLA 는 WidowX 및 Google Robot embodiment 에서 수행한 29 개의 evaluation task 에 걸쳐 이전 state-of-the-art VLA 인 55B-parameter RT-2-X 보다 절대 success rate 가 16.5%p 높다. 추가로 저자는 object pick-and-place 에서 table cleaning 에 이르는 7 개의 다양한 manipulation task 에 대해 선행 연구에서 탐구하지 않았던 새로운 기여인 VLA 의 효율적인 fine-tuning 전략을 조사한다.

저자는 fine-tuning 된 OpenVLA policy 가 Octo 와 같은 fine-tuning 된 pretrained policy 보다 명확하게 높은 성능을 달성함을 발견한다. Diffusion policy 를 사용한 from-scratch imitation learning 과 비교하여, fine-tuning 된 OpenVLA 는 여러 object 가 있는 multi-task 환경에서 language 를 behavior 에 grounding 하는 task 에 대해 상당한 성능 향상을 보인다. 이러한 결과에 이어 저자는 성능 저하 없이 대규모 server node 대신 consumer-grade GPU 에서 OpenVLA model 의 adaptation 을 용이하게 하기 위해 low-rank adaptation (LoRA) 및 model quantization 을 활용하는 computation-efficient fine-tuning 방법의 효과를 최초로 입증한다. 마지막 기여로서 저자는 이러한 resource 가 robotics 를 위한 VLA 를 탐구하고 adaptation 하는 후속 연구를 가능하게 하기를 바라며, 모든 model, deployment 및 fine-tuning notebook, large-scale VLA training 을 위한 OpenVLA codebase 를 open-source 로 공개한다.

# 2. Related Work

#### Visually-Conditioned Language Models

Input image 및 language prompt 로부터 natural language 를 생성하도록 Internet-scale data 에서 학습된 visually-conditioned language model (VLM) 은 visual question answering 에서 object localization 에 이르기까지 수많은 application 에 도입되었다. 최근 VLM 의 발전을 이끄는 주요 진전 중 하나는 pretrained vision encoder 의 feature 와 pretrained language model 을 연결하는 model architecture 이며, 이는 computer vision 및 natural language modeling 양쪽의 발전을 직접 활용하여 강력한 multimodal model 을 생성한다.

초기 연구는 vision feature 와 language feature 사이의 cross-attention 을 수행하기 위한 다양한 architecture 를 탐구하였으나, 새로운 open-source VLM 은 더 단순한 'patch-as-token' 접근법으로 수렴하였다. 이 접근법에서는 pretrained visual transformer 의 patch feature 를 token 으로 취급한 후 language model 의 input space 로 projection 한다. 이러한 단순성은 large-scale language model training 을 위한 기존 tool 을 VLM training 에 쉽게 재활용할 수 있게 한다. 저자는 VLA training 의 규모를 확장하기 위해 이러한 tool 을 사용하며, 구체적으로 Karamcheti et al. 의 VLM 을 pretrained backbone 으로 사용한다. 해당 VLM 은 multi-resolution visual feature 를 통해 학습되며, visual generalization 을 돕기 위해 DINOv2 의 low-level spatial information 과 SigLIP 의 higher-level semantics 를 fusion 하기 때문이다.

#### Generalist Robot Policies

최근 robotics 연구의 한 가지 경향은 여러 robot embodiment 에 걸친 대규모의 다양한 robot dataset 에서 multi-task 'generalist' robot policy 를 학습하는 것이다. 특히 Octo 는 별도의 adaptation 없이 여러 robot 을 제어할 수 있고 새로운 robot setup 에 유연하게 fine-tuning 할 수 있는 generalist policy 를 학습한다.

이러한 접근법과 OpenVLA 사이의 핵심 차이점은 model architecture 이다. Octo 와 같은 선행 연구는 일반적으로 language embedding 또는 visual encoder 와 같은 pretrained component 를 scratch 부터 initialize 된 추가 model component 와 결합하며, policy training 과정에서 이들을 서로 연결하는 방법을 학습한다. 이러한 연구와 달리 OpenVLA 는 robot action 을 language model vocabulary 의 token 으로 취급하여 VLM 이 robot action 을 생성하도록 직접 fine-tuning 하는 보다 end-to-end 인 접근법을 채택한다. 저자의 experimental evaluation 은 이처럼 단순하면서도 scalable 한 pipeline 이 기존 generalist policy 에 비해 성능 및 generalization 능력을 크게 향상함을 보여준다.

#### Vision-Language-Action Models

다수의 연구는 robotics 에 VLM 을 사용하는 방법을 탐구하였다. e.g., visual state representation, object detection, high-level planning 및 feedback signal 제공에 VLM 을 활용하였다. 다른 연구에서는 VLM 을 end-to-end visuomotor manipulation policy 에 직접 통합하지만, policy architecture 에 상당한 구조를 추가하거나 calibration 된 camera 를 요구하므로 적용 가능성이 제한된다. 최근 여러 연구는 저자의 방법과 유사한 방법을 탐구하였으며, robot action 을 예측하도록 대규모 pretrained VLM 을 직접 fine-tuning 하였다. 이러한 model 은 robot control action 을 VLM backbone 에 직접 통합하므로 흔히 vision-language-action model (VLA) 이라고 불린다. 여기에는 세 가지 주요 이점이 있다.

* 대규모 Internet-scale vision-language dataset 에서 pretrained vision component 와 language component 의 alignment 가 수행된다.
* Robot control 을 위해 특수하게 설계되지 않은 generic architecture 를 사용하므로 최신 VLM training 의 기반이 되는 scalable infrastructure 를 활용할 수 있고, 최소한의 code 수정으로 billion-parameter policy training 까지 확장할 수 있다.
* Robotics 가 VLM 의 급속한 발전으로부터 직접적인 이점을 얻을 수 있는 경로를 제공한다.

기존 VLA 연구는 단일 robot 또는 simulation setup 에서의 training 및 evaluation 에 집중하여 generality 가 부족하거나, closed model 이므로 새로운 robot setup 에 대한 효율적인 fine-tuning 을 지원하지 않는다. 가장 밀접하게 관련된 RT-2-X 는 Open X-Embodiment dataset 에서 55B-parameter VLA policy 를 학습하며 generalist manipulation policy 에서 state-of-the-art 성능을 보여준다. 그러나 저자의 연구는 RT-2-X 와 여러 중요한 측면에서 차이가 있다.

* 강력한 open VLM backbone 과 더 풍부한 robot pretraining dataset 을 결합하여, OpenVLA 는 약 한 자릿수 규모만큼 더 작은 model 임에도 저자의 실험에서 RT-2-X 보다 높은 성능을 달성한다.
* 저자는 새로운 target setup 에 대한 OpenVLA model 의 fine-tuning 을 철저하게 조사하지만, RT-2-X 는 fine-tuning setting 을 조사하지 않는다.
* 저자는 VLA 에 대한 최신 parameter-efficient fine-tuning 및 quantization 접근법의 효과를 최초로 입증한다.
* OpenVLA 는 최초의 open-source generalist VLA 이므로 VLA training, data mixture, objective 및 inference 에 대한 후속 연구를 지원한다.

# 3. The OpenVLA Model

저자는 Open X-Embodiment dataset 의 970k 개 robot demonstration 으로 학습한 7B-parameter vision-language-action model (VLA) 인 OpenVLA model 을 제안한다. VLA model 을 개발하기 위한 best practice 에는 아직 대부분 탐구되지 않은 많은 질문이 존재한다. e.g., training 에 사용하기에 가장 적합한 model backbone, dataset 및 hyperparameter 는 무엇인가? 아래에서 저자는 OpenVLA 개발 접근법을 상세히 설명하고 주요 발견을 정리한다. 구체적으로 먼저 OpenVLA 의 backbone 을 구성하는 최신 VLM 의 간략한 개요를 제공하고 (Sec. 3.1), 기본 training recipe 및 dataset 을 설명하며 (Sec. 3.2 및 Sec. 3.3), 주요 design decision 을 논의하고 (Sec. 3.4), training 및 inference 에 사용된 infrastructure 를 상세히 제공한다 (Sec. 3.5).

## 3.1 Preliminaries: Vision-Language Models

대부분의 최신 VLM architecture 는 세 가지 주요 부분으로 구성된다 (Fig. 2 참조).

![Figure 2](images/image-1.png)

* Image input 을 여러 'image patch embedding' 으로 mapping 하는 visual encoder.
* Visual encoder 의 output embedding 을 받아 language model 의 input space 로 mapping 하는 projector.
* Large language model (LLM) backbone.

VLM training 동안 model 은 다양한 Internet source 에서 수집 및 선별한 paired 또는 interleaved vision-language data 에서 next text token prediction objective 를 사용하여 end-to-end 로 학습된다.

본 연구에서 저자는 Prismatic-7B VLM 을 기반으로 한다. Prismatic 은 앞서 설명한 표준 architecture 를 따르며, 600M-parameter visual encoder, 작은 2-layer MLP projector 및 7B-parameter Llama 2 language model backbone 으로 구성된다. 특히 Prismatic 은 pretrained SigLIP 및 DINOv2 model 로 구성된 두 부분의 visual encoder 를 사용한다. Input image patch 는 두 encoder 를 각각 통과하며, 결과 feature vector 는 channel-wise 로 concatenate 된다. CLIP 또는 SigLIP 만을 사용하는 encoder 와 같이 더 일반적으로 사용되는 vision encoder 와 달리, DINOv2 feature 를 추가하는 것은 spatial reasoning 향상에 도움이 되는 것으로 나타났으며, 이는 robot control 에 특히 유용할 수 있다.

SigLIP, DINOv2 및 Llama 2 는 각각의 training data 에 대한 상세 정보를 공개하지 않으며, 이들 data 는 각각 Internet 에서 얻은 수조 개의 token 규모의 image-text, image-only 및 text-only data 로 구성되었을 가능성이 높다. Prismatic VLM 은 이러한 component 를 기반으로 LLaVA 1.5 data mixture 를 사용하여 fine-tuning 되며, 이 mixture 는 open-source dataset 에서 얻은 총 약 1M 개의 image-text 및 text-only data sample 을 포함한다.

## 3.2 OpenVLA Training Procedure

OpenVLA 를 학습하기 위해 저자는 robot action prediction 을 수행하도록 pretrained Prismatic-7B VLM backbone 을 fine-tuning 한다 (Fig. 2 참조). 저자는 action prediction 문제를 'vision-language' task 로 정식화하며, input observation image 와 natural language task instruction 을 예측된 robot action 의 문자열로 mapping 한다. VLM 의 language model backbone 이 robot action 을 예측할 수 있도록 continuous robot action 을 language model tokenizer 에서 사용하는 discrete token 으로 mapping 하여 LLM 의 output space 에서 action 을 표현한다.

Brohan et al. 의 방법을 따라 저자는 robot action 의 각 dimension 을 개별적으로 256 개의 bin 중 하나로 discretization 한다. 각 action dimension 에 대해 training data 내 action 의 1st quantile 과 99th quantile 사이의 구간을 균등하게 나누도록 bin width 를 설정한다. Brohan et al. 이 사용한 min-max bound 대신 quantile 을 사용하면, 그렇지 않을 경우 discretization interval 을 급격하게 확대하고 action discretization 의 유효 granularity 를 감소시킬 수 있는 data 내 outlier action 을 무시할 수 있다.

이러한 discretization 을 통해 $N$-dimensional robot action 에 대해 $[0, \ldots, 255]$ 에 속하는 $N$ 개의 discrete integer 를 얻는다. 안타깝게도 OpenVLA 의 language backbone 에서 사용하는 Llama tokenizer 는 fine-tuning 동안 새로 도입되는 token 을 위한 'special token' 을 100 개만 확보해 두는데, 이는 저자의 action discretization 에 필요한 256 개의 token 보다 적다. 따라서 저자는 다시 단순성을 선택하여 Brohan et al. 의 접근법을 따르고, Llama tokenizer vocabulary 에서 가장 적게 사용되는 256 개의 token (마지막 256 개의 token 에 해당함) 을 저자의 action token 으로 단순히 덮어쓴다.

Action 이 token sequence 로 처리되면 OpenVLA 는 표준 next-token prediction objective 를 사용하여 학습되며, 예측된 action token 에 대해서만 cross-entropy loss 를 계산한다. 저자는 이러한 training procedure 구현을 위한 주요 design decision 을 Sec. 3.4 에서 논의한다. 다음으로 OpenVLA training 에 사용하는 robot dataset 을 설명한다.

## 3.3 Training Data

OpenVLA training dataset 구축의 목표는 매우 다양한 robot embodiment, scene 및 task 를 포착하는 것이다. 이는 최종 model 이 별도의 adaptation 없이 다양한 robot 을 제어할 수 있게 하며 새로운 robot setup 에 대한 효율적인 fine-tuning 을 가능하게 한다. 저자는 training dataset 을 구성하기 위한 기반으로 Open X-Embodiment dataset (OpenX) 을 활용한다. 논문 작성 시점에 전체 OpenX dataset 은 70 개가 넘는 개별 robot dataset 및 2M 개가 넘는 robot trajectory 로 구성되며, 대규모 community 의 노력을 통해 일관되고 사용하기 쉬운 data format 으로 통합되었다. 이 data 에서 실용적으로 training 을 수행하기 위해 저자는 raw dataset 에 여러 단계의 data curation 을 적용한다.

이 curation 의 목표는 다음 두 가지를 보장하는 것이다.[^2]

* 모든 training dataset 에 걸쳐 일관된 input 및 output space 를 확보한다.
  * 이를 위해 저자는 기존 연구를 따라 적어도 하나의 third-person camera 를 사용하고 single-arm end-effector control 을 사용하는 manipulation dataset 만 포함하도록 training dataset 을 제한한다.
* 최종 training mixture 에서 embodiment, task 및 scene 의 균형 잡힌 구성을 확보한다.
  * 이를 위해 저자는 첫 번째 filtering 단계를 통과한 모든 dataset 에 대해 Octo 의 data mixture weight 를 활용한다.
  * Octo 는 heuristic 을 통해 diversity 가 낮은 dataset 의 weight 를 낮추거나 제거하며, task 및 scene diversity 가 높은 dataset 의 weight 를 높인다. 자세한 내용은 Octo Model Team et al. 을 참조한다.

또한 저자는 Octo 공개 이후 OpenX dataset 에 추가된 DROID dataset 을 비롯한 몇몇 추가 dataset 을 training mixture 에 포함하는 실험을 수행하였다. 다만 DROID 에 대해서는 10% 의 보수적인 mixture weight 를 사용하였다. 실제로 저자는 training 전반에 걸쳐 DROID 에 대한 action token accuracy 가 낮게 유지됨을 발견했으며, 이는 향후 해당 dataset 의 diversity 에 fitting 하기 위해 더 높은 mixture weight 또는 더 큰 model 이 필요할 수 있음을 시사한다. 최종 model 의 품질을 저해하지 않기 위해 저자는 training 의 마지막 3 분의 1 구간에서 DROID 를 data mixture 에서 제거하였다. 사용된 dataset 과 mixture weight 의 전체 개요는 Appendix A 에 제공된다.

## 3.4 OpenVLA Design Decisions

OpenVLA model 을 개발할 때 저자는 최종 model training 을 시작하기 전에 더 작은 규모의 실험에서 다양한 design decision 을 탐구하였다. 구체적으로 초기 실험에서는 iteration speed 를 높이고 computational cost 를 감소시키기 위해 전체 OpenX mixture 에서 학습하는 대신 BridgeData V2 에서 OpenVLA model 을 학습하고 평가하였다. 아래는 이러한 탐구에서 얻은 주요 발견이다.

#### VLM Backbone

초기에 저자는 여러 VLM backbone 을 실험하였다. Prismatic 외에도 robot action prediction 을 위해 IDEFICS-1 과 LLaVA 를 fine-tuning 하는 방법을 시험하였다.

* LLaVA 와 IDEFICS-1 은 scene 에 하나의 object 만 존재하는 task 에서 유사한 성능을 보였으나, LLaVA 는 scene 에 여러 object 가 포함되고 policy 가 올바른 object, i.e., language instruction 에 명시된 object 를 manipulation 해야 하는 task 에서 더 강력한 language grounding 을 보여주었다.
  * 구체적으로 BridgeData V2 의 sink environment 에서 5 개의 language grounding task 에 대해 평균한 절대 success rate 는 LLaVA 가 IDEFICS-1 보다 35%p 높았다.
* Fine-tuning 된 Prismatic VLM policy 는 추가적인 성능 향상을 달성하였으며, 단순한 single-object task 와 multi-object language grounding task 모두에서 LLaVA policy 보다 절대 success rate 가 약 10%p 높았다.
  * 저자는 이러한 성능 차이가 fusion 된 SigLIP-DINOv2 backbone 이 제공하는 향상된 spatial reasoning 능력에 기인한다고 본다 (Sec. 3.1 참조).

성능 향상 외에도 Prismatic 은 modular 하고 사용하기 쉬운 codebase 를 제공하므로, 저자는 최종적으로 이를 OpenVLA model 의 backbone 으로 선택하였다.

#### Image Resolution

Input image 의 resolution 은 VLA training 의 computational requirement 에 상당한 영향을 미친다. 더 높은 resolution 의 image 는 더 많은 image patch token 을 생성하여 context length 가 길어지고, 이에 따라 training computation 이 quadratic 하게 증가하기 때문이다. 저자는 $224 \times 224$ pixel 및 $384 \times 384$ pixel input 을 사용하는 VLA 를 비교하였으나, evaluation 에서 성능 차이를 발견하지 못했으며 후자의 training 에 3 배 더 오랜 시간이 소요되었다. 따라서 최종 OpenVLA model 에는 $224 \times 224$ pixel 의 resolution 을 선택한다. 다수의 VLM benchmark 에서는 resolution 증가가 성능을 향상시키지만, 저자는 VLA 에 대해서는 아직 이러한 경향을 관찰하지 못하였다.

#### Fine-Tuning Vision Encoder

VLM 에 대한 선행 연구에서는 VLM training 동안 vision encoder 를 freeze 하는 것이 일반적으로 더 높은 성능으로 이어짐을 발견하였다. 직관적으로 frozen vision encoder 는 Internet-scale pretraining 에서 학습한 robust feature 를 더 잘 보존할 수 있다. 그러나 저자는 VLA training 동안 vision encoder 를 fine-tuning 하는 것이 우수한 VLA 성능을 달성하는 데 중요하다는 것을 발견하였다. 저자는 pretrained vision backbone 이 정밀한 robotic control 을 가능하게 하는 데 필요한 scene 내 중요 부분의 fine-grained spatial detail 을 충분히 포착하지 못할 수 있다고 가정한다.

#### Training Epochs

일반적인 LLM 또는 VLM training 은 training dataset 을 최대 한두 epoch 순회한다. 반면 저자는 VLA training 에서 training dataset 을 훨씬 더 많이 순회하는 것이 중요하며, training action token accuracy 가 95% 를 넘어설 때까지 실제 robot 에서의 성능이 지속적으로 증가함을 발견하였다. 최종 training 은 training dataset 을 27 epoch 순회한다.

#### Learning Rate

저자는 VLA training 을 위해 여러 order of magnitude 에 걸쳐 learning rate 를 sweep 하였으며, 고정된 learning rate $2 \times 10^{-5}$ (VLM pretraining 에서 사용한 것과 동일한 learning rate) 를 사용했을 때 가장 우수한 결과를 달성하였다. Learning rate warmup 의 이점은 발견하지 못하였다.

## 3.5 Infrastructure for Training and Inference

최종 OpenVLA model 은 64 개의 A100 GPU 로 구성된 cluster 에서 batch size 2048 을 사용하여 14 일 동안, 즉 총 21,500 A100-hour 동안 학습된다. Inference 동안 OpenVLA 를 bfloat16 precision 으로 load 할 때 (i.e., quantization 없이) 15 GB 의 GPU memory 가 필요하며, compilation, speculative decoding 또는 기타 inference 가속 기법 없이 단일 NVIDIA RTX 4090 GPU 에서 약 6 Hz 로 실행된다. Sec. 5.4 에 제시된 것처럼 quantization 을 통해 실제 robotics task 의 성능 저하 없이 inference 동안 OpenVLA 의 memory footprint 를 추가로 감소시킬 수 있다.

저자는 다양한 consumer-grade 및 server-grade GPU 에서의 inference speed 를 Fig. 6 에 보고한다. 편의성을 위해 저자는 robot 으로 action prediction 을 실시간으로 원격 streaming 할 수 있도록 remote VLA inference server 를 구현하며, 이를 통해 robot 제어를 위해 강력한 local computing device 에 접근해야 하는 요구 사항을 제거한다. 저자는 이러한 remote inference solution 을 open-source code 공개의 일부로 배포한다 (Sec. 4).

# 4. The OpenVLA Codebase

Model 과 함께 저자는 VLA model 을 학습하기 위한 modular PyTorch codebase 인 OpenVLA codebase 를 공개한다 (https://openvla.github.io 참조). 이 codebase 는 개별 GPU 에서 VLA 를 fine-tuning 하는 것부터 multi-node GPU cluster 에서 billion-parameter VLA 를 학습하는 것까지 확장할 수 있으며, automatic mixed precision (AMP, PyTorch), FlashAttention 및 fully sharded data parallelism (FSDP) 과 같은 대규모 transformer model training 을 위한 최신 기법을 지원한다. OpenVLA codebase 는 별도의 설정 없이 Open X dataset 에서의 training 을 완전히 지원하고 HuggingFace 의 AutoModel class 와 통합되며, LoRA fine-tuning 및 quantized model inference 를 지원한다.

# 5. Experiments

저자의 experimental evaluation 목표는 OpenVLA 가 별도의 adaptation 없이 강력한 multi-robot control policy 로 작동할 수 있는 능력과 새로운 robot task 에 대한 fine-tuning 의 우수한 initialization 이 될 수 있는 능력을 평가하는 것이다. 구체적으로 저자는 다음 질문에 답하고자 한다.

1. 여러 robot 및 다양한 유형의 generalization 에 대해 평가할 때, OpenVLA 는 기존 generalist robot policy 와 비교하여 어떠한 성능을 보이는가?
2. OpenVLA 를 새로운 robot setup 및 task 에 효과적으로 fine-tuning 할 수 있는가? 그리고 state-of-the-art data-efficient imitation learning 접근법과 비교하여 어떠한 성능을 보이는가?
3. Parameter-efficient fine-tuning 및 quantization 을 사용하여 OpenVLA model 의 training 및 inference 에 대한 computational requirement 를 줄이고 접근성을 높일 수 있는가? 성능과 computation 사이의 trade-off 는 무엇인가?

## 5.1 Direct Evaluations on Multiple Robot Platforms

#### Robot Setups and Tasks

저자는 두 가지 robot embodiment 에서 OpenVLA 의 별도 adaptation 없는 성능을 평가한다. BridgeData V2 evaluation 에서 사용된 WidowX robot (Fig. 1 왼쪽 참조) 과 RT-1 및 RT-2 evaluation 에서 사용된 mobile manipulation robot ('Google robot'; Fig. 1 가운데 참조) 이다. 두 platform 모두 기존 연구에서 generalist robot policy 를 평가하는 데 광범위하게 사용되었다.

저자는 각 environment 에서 다양한 generalization 축을 포괄하는 종합적인 evaluation task 집합을 정의한다.

* Visual generalization: 학습 중 보지 못한 background, distractor object, object 의 색상 및 외형.
* Motion generalization: 학습 중 보지 못한 object position 및 orientation.
* Physical generalization: 학습 중 보지 못한 object size 및 shape.
* Semantic generalization: 학습 중 보지 못한 target object, instruction 및 Internet 에서 얻은 concept.

또한 저자는 여러 object 가 포함된 scene 에서 language conditioning 능력을 평가하며, policy 가 user prompt 에 명시된 올바른 target object 를 manipulation 할 수 있는지를 시험한다. BridgeData V2 및 Google robot evaluation 의 예시 task image 는 각각 Fig. 3 과 Fig. 4 의 하단을 참조한다.

전체적으로 저자는 각 방법에 대해 BridgeData V2 실험에서 170 회의 rollout (17 개 task 에 대해 각각 10 회의 trial) 을 수행하고, Google robot 실험에서 60 회의 rollout (12 개 task 에 대해 각각 5 회의 trial) 을 수행하였다. 모든 task 의 상세한 구성 및 이들이 training data 와 어떻게 다른지는 Appendix B 에 제시된다. 공정한 비교를 보장하기 위해 본 section 및 이후 section 의 모든 evaluation 은 동일한 초기 robot state 및 object state 집합에서 동일한 task 를 수행하는 A/B evaluation 으로 진행된다.

#### Comparisons

저자는 OpenVLA 의 성능을 기존 세 가지 generalist manipulation policy 인 RT-1-X, RT-2-X 및 Octo 와 비교한다.

* RT-1-X (35M parameter) 와 Octo (93M parameter) 는 OpenX dataset 의 subset 에서 scratch 부터 학습된 transformer policy 이며, Octo 는 open-source manipulation policy 중 state-of-the-art model 이다.
* RT-2-X (55B parameter) 는 Internet-pretrained vision 및 language backbone 을 활용하는 state-of-the-art closed-source VLA 이다.

BridgeData V2 evaluation 의 결과는 Fig. 3 에, Google robot evaluation 의 결과는 Fig. 4 에 정리되어 있다 (task 별 상세 결과는 Appendix 의 Tab. 4 및 Tab. 6 참조).

![Figure 3](images/image-2.png)

![Figure 4](images/image-3.png)

* 저자는 RT-1-X 와 Octo 모두 평가된 task 에서 어려움을 겪으며, 특히 distractor 가 존재할 때 올바른 object 를 manipulation 하지 못하는 경우가 빈번하고 일부 경우에는 robot 이 목적 없이 arm 을 이리저리 움직이게 한다는 것을 발견하였다.
  * 저자의 evaluation 은 Internet-pretrained VLA model 에 더 어려운 문제를 제시하기 위해 기존 연구에서 수행한 evaluation 보다 훨씬 더 높은 수준의 generalization 을 시험한다는 점에 유의한다.
  * 따라서 Internet pretraining 을 수행하지 않은 model 의 낮은 성능은 예상되는 결과이다.
* RT-2-X 는 RT-1-X 및 Octo 보다 명확하게 높은 성능을 달성하며, robotics 에서 대규모 pretrained VLM 의 이점을 보여준다.
* 특히 OpenVLA 는 약 한 자릿수 규모만큼 더 작은 model (7B 대 55B parameter) 임에도 Google robot evaluation 에서 RT-2-X 와 유사한 성능을 달성하며, BridgeData V2 evaluation 에서는 RT-2-X 보다 상당히 높은 성능을 달성한다.
  * 정성적으로 저자는 RT-2-X 와 OpenVLA 모두 다른 평가 model 보다 현저하게 더 robust 한 behavior 를 보인다는 것을 발견하였다.
  * e.g., distractor object 가 존재할 때 올바른 object 에 접근하고, target object 의 orientation 에 맞추어 robot 의 end-effector orientation 을 적절하게 정렬하며, object 를 불안정하게 grasp 하는 것과 같은 실수로부터도 recovery 한다 (정성적인 rollout 예시는 https://openvla.github.io 참조).
* Fig. 3 에 나타난 것처럼 RT-2-X 는 semantic generalization task 에서 더 높은 성능을 달성한다.
  * 이는 RT-2-X 가 더 큰 규모의 Internet pretraining data 를 사용하고, OpenVLA 처럼 robot data 에서만 fine-tuning 하는 대신 pretraining knowledge 를 더 잘 보존하기 위해 robot action data 와 Internet pretraining data 를 함께 사용하여 co-fine-tuning 한다는 점을 고려할 때 예상되는 결과이다.
* 그러나 OpenVLA 는 BridgeData V2 및 Google robot evaluation 모두에서 그 외 모든 task category 에 대해 유사하거나 더 높은 성능을 보인다.
  * 이러한 성능 차이는 여러 요인의 결합에 기인할 수 있다.
  * 저자는 OpenVLA 를 위해 RT-2-X 의 350k 개 trajectory 보다 훨씬 큰 970k 개 trajectory 의 training dataset 을 구성하였다.
  * 저자는 training dataset 에 대해 더 신중한 cleaning 을 수행하였으며, e.g., Bridge dataset 에서 모든 값이 0 인 action 을 filtering 하였다 (상세한 논의는 Appendix C 참조).
  * OpenVLA 는 pretrained semantic feature 와 spatial feature 를 결합하는 fused vision encoder 를 사용한다.
  * 이러한 component 의 ablation analysis 는 Appendix D 를 참조한다.

## 5.2 Data-Efficient Adaptation to New Robot Setups

기존 연구는 주로 별도의 adaptation 없이 VLA 를 직접 평가하는 데 집중하였으나, 새로운 task 및 robot setup 에 VLA model 을 효과적으로 fine-tuning 하는 방법은 아직 대부분 탐구되지 않았으며, 이는 VLA 의 광범위한 도입을 위한 핵심 요소이다. 본 section 에서 저자는 OpenVLA 를 새로운 실제 robot setup 에 빠르게 adaptation 할 수 있는 능력을 조사한다 (simulation 에서의 fine-tuning 실험은 Appendix E 참조).

#### Robot Setups and Tasks

저자는 target task 의 10–150 개 demonstration 을 포함하는 작은 dataset 을 사용하여 모든 model parameter 를 full fine-tuning 하는 단순한 OpenVLA model fine-tuning recipe 를 시험한다 (Fig. 5 참조; parameter-efficient fine-tuning 접근법은 Sec. 5.3 에서 탐구한다). 저자는 다음 두 가지 setup 에서 OpenVLA 를 시험한다.

* Franka-Tabletop: table 에 고정된 stationary Franka Emika Panda 7-DoF robot arm.
* Franka-DROID: 최근 공개된 DROID dataset 의 Franka robot arm setup 으로, 이동 가능한 standing desk 에 장착되어 있다.

두 setup 은 각각 5 Hz 및 15 Hz 의 non-blocking controller 를 사용한다. 저자는 Franka robot arm 이 robot learning community 에서 광범위하게 사용되며 OpenVLA fine-tuning 의 유력한 'target' 이므로 fine-tuning 실험의 target embodiment 로 선택한다. 다양한 use case 에 대한 OpenVLA 의 적용 가능성을 시험하기 위해 서로 다른 control frequency 를 갖는 setup 에서 시험한다.

#### Comparisons

저자는 다음 방법들과 비교한다.

* Scratch 부터 학습된 state-of-the-art data-efficient imitation learning 접근법인 Diffusion Policy.
* OpenVLA 의 input 및 output specification 과 일치하는 Diffusion Policy 의 variant 인 Diffusion Policy (matched).[^3]
* Target dataset 에서 fine-tuning 된 Octo. Octo 는 현재 fine-tuning 을 지원하는 가장 우수한 generalist policy 이기 때문이다 (RT-2-X 는 inference API 를 통해 fine-tuning 을 지원하지 않는다).
* 동일한 target dataset 에서 fine-tuning 된 OpenVLA. 저자는 그 결과로 얻은 policy 를 OpenVLA 로 표기한다.
* 마지막으로 ablation 실험으로 OpenVLA (scratch) 와 비교한다. 이는 large-scale robot pretraining 의 이점을 평가하기 위해 OpenX 에서 pre-train 된 OpenVLA model 을 fine-tuning 하는 대신, 기반 Prismatic VLM 을 target robot setup 에서 직접 fine-tuning 하는 방법이다.

저자는 결과를 Fig. 5 에 제시한다 (task 별 상세 결과는 Appendix 의 Tab. 7 참조).

![Figure 5](images/image-4.png)

* 저자는 두 variant 의 Diffusion Policy 모두 'Put Carrot in Bowl' 및 'Pour Corn into Pot' 과 같은 범위가 좁은 single-instruction task 에서 generalist policy 인 Octo 및 OpenVLA 와 경쟁할 만한 성능을 보이거나 더 높은 성능을 달성함을 발견하였다.
* 그러나 pretrained generalist policy 는 scene 내 여러 object 를 포함하며 language conditioning 을 요구하는 더 다양한 fine-tuning task 에서 더 높은 성능을 달성한다.
  * Octo 와 OpenVLA 에 대한 OpenX pretraining 은 language grounding 이 중요한 이러한 더 다양한 task 에 model 이 더 잘 adaptation 할 수 있게 한다.
  * 저자는 OpenVLA (scratch) 의 더 낮은 성능에서 이에 대한 근거를 확인한다.
* 전체적으로 저자는 OpenVLA 가 가장 높은 평균 성능을 달성함을 발견하였다.
  * 특히 대부분의 선행 방법은 범위가 좁은 single-instruction task 또는 다양한 multi-instruction task 중 한쪽에서만 강력한 성능을 달성하므로 success rate 의 편차가 매우 크다.
  * OpenVLA 는 평가된 모든 task 에서 적어도 50% 의 success rate 를 달성하는 유일한 접근법이다. 이는 OpenVLA 가 imitation learning task 에 대한 강력한 기본 선택지가 될 수 있으며, 특히 다양한 language instruction 을 포함하는 경우에 그러하다는 것을 시사한다.
* 범위는 좁지만 높은 dexterity 를 요구하는 task 에서는 Diffusion Policy 가 여전히 더 부드럽고 정밀한 trajectory 를 보여준다.
  * Diffusion Policy 에서 구현한 것과 같이 action chunking 및 temporal smoothing 을 도입하면 OpenVLA 가 동일한 수준의 dexterity 를 달성하는 데 도움이 될 수 있으며, 이는 향후 연구의 유망한 방향일 수 있다 (현재 한계에 대한 상세한 논의는 Sec. 6 참조).

## 5.3 Parameter-Efficient Fine-Tuning

이전 section 의 OpenVLA full fine-tuning 은 높은 성능을 달성하기 위해 task 당 8 개의 A100 GPU 를 5–15 시간 동안 사용하였다 (dataset size 에 따라 달라짐). 이는 VLA pretraining 에 필요한 computation 보다 상당히 적지만, 본 section 에서 저자는 computation 및 parameter 측면에서 더욱 효율적인 fine-tuning 접근법을 탐구하고 그 효과를 조사한다.

구체적으로 저자는 다음 fine-tuning 접근법을 비교한다.

* **Full fine-tuning:** Sec. 5.2 에서 설명한 것처럼 fine-tuning 동안 모든 weight 를 update 한다.
* **Last layer only:** OpenVLA 의 transformer backbone 의 마지막 layer 와 token embedding matrix 만 fine-tuning 한다.
* **Frozen vision:** Vision encoder 를 freeze 하고 그 외 모든 weight 를 fine-tuning 한다.
* **Sandwich fine-tuning:** Vision encoder, token embedding matrix 및 마지막 layer 를 unfreeze 한다.
* **LoRA:** Hu et al. 의 널리 사용되는 low-rank adaptation 기법을 여러 rank 값 $r$ 에 대해 사용하며, model 의 모든 linear layer 에 적용한다.

저자는 여러 Franka-Tabletop task 에 걸친 fine-tuning success rate 와 training parameter 수 및 GPU memory requirement 를 Tab. 1 에 보고한다.[^4]

![Table 1](images/image-5.png)

* 저자는 network 의 마지막 layer 만 fine-tuning 하거나 vision encoder 를 freeze 하는 것이 낮은 성능으로 이어진다는 것을 발견하였다. 이는 target scene 에 대한 visual feature 의 추가적인 adaptation 이 중요하다는 것을 시사한다.
* 이와 달리 'sandwich fine-tuning' 은 vision encoder 를 fine-tuning 하기 때문에 더 우수한 성능을 달성하며, 전체 LLM backbone 을 fine-tuning 하지 않으므로 더 적은 GPU memory 를 소비한다.
* 마지막으로 LoRA 는 성능과 training memory consumption 사이에서 가장 우수한 trade-off 를 달성한다. 'Sandwich fine-tuning' 보다 높은 성능을 달성하며, parameter 의 1.4% 만 fine-tuning 하면서 full fine-tuning 과 동일한 수준의 성능을 달성한다.
  * 저자는 LoRA rank 가 policy 성능에 미치는 영향이 무시할 수 있을 정도로 작다는 것을 발견하였으므로 기본 rank 로 $r=32$ 를 사용할 것을 권장한다.
  * LoRA 를 사용하면 단일 A100 GPU 에서 10–15 시간 이내에 새로운 task 에 대해 OpenVLA 를 fine-tuning 할 수 있으며, 이는 full fine-tuning 과 비교하여 computation 을 8 배 감소시킨 것이다.

## 5.4 Memory-Efficient Inference via Quantization

7B-parameter model 인 OpenVLA 는 100M 미만의 parameter 를 갖는 Octo 와 같은 기존 open-source generalist policy 보다 inference 시 더 많은 memory 를 소비한다. 저자는 LLM serving 의 best practice 를 따라 inference 를 위해 OpenVLA 를 bfloat16 precision 으로 저장하고 load 한다 (저자의 기본 접근법). 이는 memory footprint 를 절반으로 줄이며, 16 GB 의 GPU memory 만을 갖는 GPU 에서 OpenVLA 를 serving 할 수 있게 한다. 본 section 에서 저자는 LLM serving 을 위해 개발된 최신 quantization 기법을 사용하여 policy inference 에 필요한 memory 를 추가로 줄이고 VLA policy 에 대한 접근성을 확대할 수 있는지 시험한다. 이러한 접근법은 network 의 weight 를 더 낮은 precision 으로 load 하므로, inference speed 및 accuracy 가 저하될 가능성을 감수하는 대신 memory requirement 를 감소시킨다.

구체적으로 저자는 8 개의 대표적인 BridgeData V2 task 에서 8-bit 및 4-bit precision 으로 OpenVLA model 을 serving 하는 방법을 조사한다. 저자는 memory footprint 와 rollout 성능을 Tab. 2 에 보고한다. 또한 다양한 consumer-grade 및 server-grade GPU 에서 달성 가능한 control frequency 를 Fig. 6 에 보고한다.

![Table 2](images/image-7.png)

![Figure 6](images/image-6.png)

* 저자는 추가된 quantization 연산의 overhead 로 인해 대부분의 GPU 에서 8-bit quantization 이 inference 를 느리게 한다는 것을 관찰하였다.
* 4-bit inference 는 감소된 GPU memory transfer 가 quantization overhead 를 상쇄하므로 더 높은 throughput 을 달성한다.
* Inference speed 감소의 결과로 저자는 8-bit quantization 에서 상당한 성능 저하를 관찰하였다.
  * Evaluation 에 사용한 A5000 GPU 에서 model 을 1.2 Hz 로만 실행할 수 있으며, 이는 BridgeData V2 task 에서 사용되는 5 Hz non-blocking controller 를 기반으로 수집된 training dataset 과 비교하여 system dynamics 를 크게 변화시킨다.[^5]
* 특히 4-bit quantization 은 GPU memory 를 절반 미만으로 요구함에도 bfloat16 half-precision inference 와 유사한 성능을 보인다.
  * 4-bit quantized model 은 A5000 에서 3 Hz 로 실행할 수 있으므로 data collection 동안의 system dynamics 에 더 가깝게 부합한다.

# 6. Discussion and Limitations

본 연구에서 저자는 별도의 adaptation 없이 cross-embodiment robot control 에 대해 강력한 성능을 달성하는 state-of-the-art open-source vision-language-action model 인 OpenVLA 를 제시하였다. 또한 parameter-efficient fine-tuning 기법을 통해 OpenVLA 를 새로운 robot setup 에 쉽게 adaptation 할 수 있음을 입증하였다.

현재 OpenVLA model 에는 몇 가지 한계가 존재한다.

* 첫째, 현재 단일 image observation 만을 지원한다.
  * 실제 robot setup 은 heterogeneous 하며 가능한 sensory input 의 범위가 매우 넓다.
  * OpenVLA 를 확장하여 여러 image 및 proprioceptive input 뿐만 아니라 observation history 를 지원하도록 하는 것은 향후 연구의 중요한 방향이다.
  * Interleaved image 및 text data 에서 pre-train 된 VLM 의 사용을 탐구하는 것은 이러한 flexible-input VLA fine-tuning 을 용이하게 할 수 있다.
* 둘째, OpenVLA 의 inference throughput 향상은 50 Hz 로 실행되는 ALOHA 와 같은 high-frequency control setup 에서 VLA control 을 가능하게 하는 데 중요하다.
  * 이는 또한 본 연구에서 조사한 것보다 더 높은 dexterity 를 요구하는 양손 manipulation task 에서 VLA 를 시험할 수 있게 할 것이다.
  * Action chunking 또는 speculative decoding 과 같은 대안적인 inference-time optimization 기법의 사용을 탐구하는 것은 잠재적인 해결책이 될 수 있다.
* 추가로 성능을 더욱 향상시킬 여지가 존재한다.
  * OpenVLA 는 기존 generalist policy 보다 높은 성능을 달성하지만, 평가된 task 에서 아직 매우 높은 reliability 를 제공하지는 않으며 일반적으로 90% 미만의 success rate 를 달성한다.
* 마지막으로 computation 의 제약으로 인해 VLA design 에 관한 많은 질문이 충분히 탐구되지 않았다.
  * Base VLM 의 size 는 VLA 성능에 어떠한 영향을 미치는가?
  * Robot action prediction data 와 Internet-scale vision-language data 를 함께 사용하는 co-training 은 VLA 성능을 상당히 향상시키는가?
  * 어떠한 visual feature 가 VLA model 에 가장 적합한가?

저자는 OpenVLA model 및 codebase 의 공개를 통해 community 가 이러한 질문을 공동으로 탐구할 수 있기를 기대한다.