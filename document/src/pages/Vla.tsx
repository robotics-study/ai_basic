import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import VlaLab from "../views/VlaLab"
import tabletop from "../../../python/ai/action/tabletop.py?raw"
import policy from "../../../python/ai/action/vla.py?raw"
import typescript from "../engine/vla.ts?raw"

const RL = "https://robotics-study.github.io/reinforce_learning_basic/algo"

const Vla = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A vision-language-action model (VLA) maps a camera image and an instruction to robot actions. RT-2 showed that this
                can be done without a new architecture (Brohan et al., 2023). The actions are written as tokens, added to the
                vocabulary of a pretrained vision-language model, and the model is fine-tuned on robot demonstrations. This page
                applies the same method to the vision-language model of the previous page and a simulated arm, and measures the
                effect of the pretraining.
            </p>} ko={<p>
                VLA(vision-language-action model)는 카메라 이미지와 instruction을 로봇의 행동으로 바꾼다. RT-2는 새로운 구조 없이 이것이 가능함을
                보였다(Brohan et al., 2023). 행동을 token으로 쓰고, 이를 pretrained vision-language model의 vocabulary에 추가한 뒤, 로봇
                demonstration 데이터로 fine-tuning한다. 이 페이지에서는 앞 페이지의 vision-language model과 시뮬레이션 로봇 팔에 같은 방법을 적용하고,
                pretraining의 효과를 측정한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                At every control step <M x="t"/> the robot receives an observation <M x="o_t"/> and must output an action <M x="a_t"/>, which changes the
                scene and hence the next observation. An instruction <M x="\ell"/> states the goal. Given is a set <M x="\mathcal{D}"/> of demonstrations,
                in which an expert carried out instructions. Sought is a policy <M x="\pi_\theta(a \mid o, \ell)"/> that completes the task when it acts
                itself. No reward and no model of the dynamics are given, so this is imitation learning. The formulation assumes that the current
                observation and the instruction contain what the expert used to choose the action. A single image shows no velocity, for example, so
                tasks that depend on it require a history of observations.
            </p>} ko={<p>
                로봇은 control step <M x="t"/>마다 observation <M x="o_t"/>를 받아 action <M x="a_t"/>를 출력해야 한다. Action은 장면을 바꾸고, 따라서 다음 observation도
                바꾼다. 목표는 instruction <M x="\ell"/>로 주어진다. 주어진 것은 expert가 instruction을 수행한 demonstration의 집합 <M x="\mathcal{D}"/>이고, 구하려는 것은 스스로
                행동할 때 task를 완수하는 policy <M x="\pi_\theta(a \mid o, \ell)"/>이다. Reward도 dynamics 모델도 주어지지 않으므로 이는 imitation learning 문제이다. 이
                정식화는 expert가 행동을 고를 때 쓴 정보가 현재 observation과 instruction에 들어 있다고 가정한다. 예를 들어 이미지 한 장에는 속도가 나타나지 않으므로, 속도에 의존하는
                task에는 과거의 observation도 필요하다.
            </p>}/>
            <T en={<p>
                The vision-language model of the previous page differs from such a policy in two respects. Its outputs are words, whereas a robot needs
                continuous quantities at a fixed rate. Its answer does not influence the next question, whereas the actions of a policy determine the
                states it will encounter. The following sections treat the representation of the actions first and the closed loop afterwards.
            </p>} ko={<p>
                앞 페이지의 vision-language model은 두 가지 점에서 이런 policy와 다르다. 첫째, 출력이 단어이다. 로봇에는 일정한 주기로 연속적인 값이 필요하다. 둘째, 답이 다음 질문에 영향을 주지
                않는다. Policy의 action은 앞으로 만날 상태를 결정한다. 아래에서는 action의 표현을 먼저 다루고, 그다음에 closed loop을 다룬다.
            </p>}/>

            <h2>{t("Task and Demonstrations", "Task와 demonstration")}</h2>
            <T en={<p>
                The table is the scene of the previous page seen from above. A gripper moves in the image plane and appears in the
                camera image as a white outline when open and a white square when closed. An instruction names one object and an
                empty cell, for example “put the blue cross at the bottom left”. A scripted expert moves to the object by at most
                three pixels per axis and step, closes, carries the object to the centre of the cell and opens. An episode succeeds
                if the object is released in the named cell within 40 steps. The expert needs 12.2 steps on average.
            </p>} ko={<p>
                탁자는 앞 페이지의 장면을 위에서 본 것이다. Gripper는 이미지 평면에서 움직이며, 카메라 이미지에서 열렸을 때는 흰 테두리, 닫혔을 때는 흰 사각형으로 보인다.
                Instruction은 물체 하나와 비어 있는 칸 하나를 지정한다. 예를 들면 “put the blue cross at the bottom left”이다. Scripted expert는
                step마다 축별로 최대 3픽셀씩 물체로 이동하고, gripper를 닫고, 물체를 칸의 중심으로 옮긴 뒤 연다. 물체를 40 step 안에 지정한 칸에 내려놓으면 성공이다.
                Expert는 평균 12.2 step이 걸린다.
            </p>}/>

            <h2>{t("Action Tokenization", "Action tokenization")}</h2>
            <T en={<p>
                Each action has three components, the moves along x and y and the gripper command. Each component is discretised and written as
                one token, so the vocabulary grows by sixteen tokens: x−3 … x+3, y−3 … y+3, open and close. The model is trained by behaviour
                cloning, that is, by maximising the likelihood of the expert's tokens:
            </p>} ko={<p>
                행동은 세 성분, 즉 x 이동, y 이동, gripper 명령으로 이루어진다. 각 성분을 discretize하여 token 하나로 쓰므로 vocabulary는 16개 늘어난다. x−3
                … x+3, y−3 … y+3, open, close이다. 모델은 behavior cloning, 즉 expert token의 likelihood를 최대화하여 학습한다.
            </p>}/>
            <Equation x="\mathcal{L}(\theta) = -\sum_{(o, \ell, a) \in \mathcal{D}} \sum_{k=1}^{3} \log p_\theta\big(a_k \mid o, \ell, a_{<k}\big)" terms={[
                ["o", t("camera image, 32×32 pixels", "카메라 이미지. 32×32 픽셀")],
                ["\\ell", t("instruction", "instruction")],
                ["a_k", t("new term: k-th action token of the expert, x move, y move and gripper", "새로 추가된 항. expert 행동의 k번째 token. x 이동, y 이동, gripper")],
                ["\\mathcal{D}", t("demonstration data, pairs of states and expert actions", "demonstration 데이터. 상태와 expert 행동의 쌍")],
                ["p_\\theta", t("the decoder's next-token distribution, restricted at decoding time to the tokens of that component", "decoder의 다음 token 분포. decode할 때는 해당 성분의 token으로 제한한다")],
            ]}/>
            <T en={<p>
                The three tokens are not predicted independently. The chain rule factorises the joint distribution, so the y move is conditioned on
                the x move that was already chosen. A softmax over all combinations would need <M x="7 \cdot 7 \cdot 2 = 98"/> outputs here
                and <M x="256^7"/> for seven dimensions with 256 bins, whereas the sequence of tokens needs only the sum of the sizes. The cost is
                one pass of the decoder per dimension.
            </p>} ko={<p>
                세 token은 서로 독립적으로 예측하지 않는다. Chain rule로 joint distribution을 분해하므로 y 이동은 이미 정한 x 이동을 조건으로 한다. 모든 조합에 대한 softmax에는 여기서{" "}
                <M x="7 \cdot 7 \cdot 2 = 98"/>개, bin이 256개인 일곱 차원에서는 <M x="256^7"/>개의 출력이 필요하지만, token의 sequence로 쓰면 크기의 합만큼만 필요하다. 그 대신
                차원마다 decoder를 한 번씩 계산해야 한다.
            </p>}/>

            <h3>{t("Quantization error", "Quantization error")}</h3>
            <T en={<p>
                The moves on this page are integers, so the tokens represent them exactly. Real actions are continuous. RT-2 divides each dimension
                uniformly into 256 bins, and OpenVLA divides the interval between the 1st and the 99th percentile of the training actions (Kim et
                al., 2024). The action is recovered as the centre of its bin:
            </p>} ko={<p>
                이 페이지의 이동량은 정수이므로 token이 정확히 표현한다. 실제 action은 연속적인 값이다. RT-2는 각 차원을 256개의 bin으로 균등하게 나누고, OpenVLA는 학습 action의 1번째와
                99번째 percentile 사이를 나눈다(Kim et al., 2024). Action은 해당 bin의 중심으로 복원한다.
            </p>}/>
            <Equation x="\begin{gathered} k = \left\lfloor \frac{a - a_{\min}}{w} \right\rfloor, \quad \hat a = a_{\min} + \left(k + \tfrac12\right) w, \quad w = \frac{a_{\max} - a_{\min}}{K}, \\[6pt] |a - \hat a| \le \frac{w}{2}, \quad \sqrt{\mathbb{E}\,(a - \hat a)^2} \approx \frac{w}{\sqrt{12}} \end{gathered}" terms={[
                ["a, \\hat a", t("action in one dimension and its reconstruction", "한 차원의 action과 복원한 값")],
                ["a_{\\min}, a_{\\max}", t("range covered by the bins; values outside are clipped", "bin이 덮는 범위. 범위 밖의 값은 clipping된다")],
                ["K", t("number of bins", "bin의 수")],
                ["w", t("new term: width of a bin", "새로 추가된 항. bin의 폭")],
                ["k", t("index of the bin, written as a token", "bin의 index. token으로 쓴다")],
            ]}/>
            <T en={<p>
                Every point of a bin lies within <M x="w/2"/> of its centre. If the action is uniformly distributed within the bin, the error is uniform
                on an interval of length <M x="w"/> and has the variance <M x="w^2/12"/>. For displacements between −50 and 50 mm and 256 bins,{" "}
                <M x="w = 0.391"/> mm, the error is at most 0.195 mm and 0.113 mm in root mean square. The displacement 12.3 mm falls into bin 159 with the
                centre 12.305 mm. If displacements are accumulated without feedback over 50 steps, the error is at most 9.8 mm, and with independent
                errors about <M x="\sqrt{50} \cdot 0.113 = 0.80"/> mm. In closed loop the next image shows the accumulated error and the policy can
                correct it. The range matters as much as the number of bins. A single outlier that doubles it also doubles <M x="w"/>, which is the
                reason for percentiles, at the price of clipping the largest actions.
            </p>} ko={<p>
                Bin 안의 모든 점은 중심에서 <M x="w/2"/> 이내에 있다. Action이 bin 안에서 균등하게 분포하면 오차는 길이 <M x="w"/>인 구간에서 균등 분포하고 분산은{" "}
                <M x="w^2/12"/>이다. 이동량의 범위가 −50 mm에서 50 mm이고 bin이 256개이면 <M x="w = 0.391"/> mm이며, 오차는 최대 0.195 mm, root mean square로 0.113 mm이다. 이동량
                12.3 mm는 bin 159에 속하고 중심은 12.305 mm이다. Feedback 없이 50 step 동안 이동량을 누적하면 오차는 최대 9.8 mm이고, 오차가 서로 독립이면 약{" "}
                <M x="\sqrt{50} \cdot 0.113 = 0.80"/> mm이다. Closed loop에서는 다음 이미지에 누적된 오차가 나타나므로 policy가 이를 수정할 수 있다. Bin의 수만큼 범위도 중요하다. Outlier
                하나 때문에 범위가 두 배가 되면 <M x="w"/>도 두 배가 된다. Percentile을 쓰는 이유가 여기에 있으며, 그 대가로 가장 큰 action은 clipping된다.
            </p>}/>

            <h3>{t("Tokens at a high control rate", "높은 control rate에서의 token")}</h3>
            <T en={<p>
                At a high control rate consecutive actions are almost equal. A model can then predict most tokens by copying the previous one, and the
                loss contains little information about the task (Pertsch et al., 2025). The number of tokens also grows. At 50 Hz, one second of a
                14-dimensional action requires 700 tokens. FAST first applies the discrete cosine transform (DCT) to each dimension of a chunk of{" "}
                <M x="H"/> actions, rounds the scaled coefficients, and compresses the resulting integers with BPE:
            </p>} ko={<p>
                Control rate가 높으면 연속된 action이 거의 같다. 이때 모델은 직전 token을 복사하는 것만으로 대부분의 token을 맞힐 수 있고, loss에는 task에 관한 정보가 거의 남지
                않는다(Pertsch et al., 2025). Token의 수도 늘어난다. 50 Hz에서 14차원 action 1초는 token 700개가 된다. FAST는 action <M x="H"/>개로 이루어진 chunk의 차원마다
                discrete cosine transform(DCT)을 적용하고, scale을 곱한 계수를 반올림한 뒤, 이 정수들을 BPE로 압축한다.
            </p>}/>
            <Equation x="c_j = \gamma_j \sum_{h=0}^{H-1} a_h \cos\!\left( \frac{\pi}{H} \left(h + \tfrac12\right) j \right), \qquad \gamma_0 = \sqrt{\tfrac{1}{H}},\;\; \gamma_{j>0} = \sqrt{\tfrac{2}{H}}, \qquad \bar c_j = \operatorname{round}(\rho\, c_j)" terms={[
                ["a_h", t("action at step h of the chunk, one dimension", "chunk의 step h에서 한 차원의 action")],
                ["H", t("number of actions in the chunk", "chunk의 action 수")],
                ["c_j", t("new term: DCT coefficient; j = 0 is the mean, large j are fast changes", "새로 추가된 항. DCT 계수. j = 0은 평균, 큰 j는 빠른 변화를 나타낸다")],
                ["\\gamma_j", t("factors that make the transform orthonormal", "변환을 orthonormal하게 하는 계수")],
                ["\\rho", t("scale; a larger value gives a smaller error and more non-zero integers", "scale. 클수록 오차가 작아지고 0이 아닌 정수가 많아진다")],
                ["\\bar c_j", t("integer that is passed to BPE", "BPE에 입력되는 정수")],
            ]}/>
            <T en={<p>
                For the chunk <M x="(0, 0.2, 0.4, 0.6)"/> the coefficients are 0.600, −0.446, 0 and −0.032. With <M x="\rho = 10"/> they become the
                integers 6, −4, 0, 0. The inverse transform of <M x="(0.6, -0.4, 0, 0)"/> is <M x="(0.039, 0.192, 0.408, 0.561)"/>. Because the
                transform is orthonormal, the error of the actions has the same Euclidean norm as the error of the coefficients, 0.056. A smooth chunk
                thus concentrates in few low frequencies. Pertsch et al. report 53 instead of 700 tokens for one second of a bimanual task at 50 Hz.
            </p>} ko={<p>
                Chunk가 <M x="(0, 0.2, 0.4, 0.6)"/>이면 계수는 0.600, −0.446, 0, −0.032이다. <M x="\rho = 10"/>이면 정수 6, −4, 0, 0이 된다.{" "}
                <M x="(0.6, -0.4, 0, 0)"/>을 역변환하면 <M x="(0.039, 0.192, 0.408, 0.561)"/>이다. 변환이 orthonormal이므로 action 오차의 Euclidean norm은 계수 오차의
                norm과 같은 0.056이다. 이처럼 매끄러운 chunk는 소수의 낮은 frequency에 집중된다. Pertsch et al.은 50 Hz의 양팔 task 1초에 token을 700개가 아니라 53개 쓴다고 보고한다.
            </p>}/>

            <h2>{t("Continuous Action Heads", "연속적인 action을 출력하는 head")}</h2>
            <T en={<p>
                The alternative to tokens is to output real numbers. The simplest choice is regression with the squared error{" "}
                <M x="\mathbb{E}\,\lVert a - f(o) \rVert^2"/>. With <M x="m(o) = \mathbb{E}[a \mid o]"/> this error equals{" "}
                <M x="\mathbb{E}\,\lVert a - m(o) \rVert^2 + \mathbb{E}\,\lVert m(o) - f(o) \rVert^2"/>, because the cross term has conditional mean zero. The
                optimum is therefore the conditional mean. Suppose that half of the demonstrations pass an obstacle on the left (<M x="a = -1"/>) and half
                on the right (<M x="a = 1"/>). The optimal regression output is 0, which leads into the obstacle. A distribution over tokens represents
                both modes. Two methods do so for continuous actions.
            </p>} ko={<p>
                Token을 쓰지 않는 방법은 실수를 직접 출력하는 것이다. 가장 간단한 방법은 squared error <M x="\mathbb{E}\,\lVert a - f(o) \rVert^2"/>를 쓰는 regression이다.{" "}
                <M x="m(o) = \mathbb{E}[a \mid o]"/>라 하면, 교차항의 조건부 평균이 0이므로 이 오차는{" "}
                <M x="\mathbb{E}\,\lVert a - m(o) \rVert^2 + \mathbb{E}\,\lVert m(o) - f(o) \rVert^2"/>과 같다. 따라서 최적해는 조건부 평균이다. Demonstration의 절반은 장애물의
                왼쪽(<M x="a = -1"/>)으로, 절반은 오른쪽(<M x="a = 1"/>)으로 지나간다고 하자. 최적 regression의 출력은 0이며, 이는 장애물로 향하는 action이다. Token의 분포는 두 mode를
                모두 표현한다. 연속적인 action에서 이를 표현하는 방법은 두 가지이다.
            </p>}/>

            <h3>Diffusion</h3>
            <T en={<p>
                Diffusion Policy (Chi et al., 2023) trains a network to remove noise from an action sequence, following the objective of Ho et al. (2020):
            </p>} ko={<p>
                Diffusion Policy(Chi et al., 2023)는 Ho et al.(2020)의 목적 함수에 따라, action sequence에서 noise를 제거하는 network를 학습한다.
            </p>}/>
            <Equation x="\begin{gathered} a^{(n)} = \sqrt{\bar\alpha_n}\, a + \sqrt{1 - \bar\alpha_n}\, \varepsilon, \qquad \mathcal{L} = \mathbb{E}_{(o, a),\, n,\, \varepsilon} \big\lVert \varepsilon - \varepsilon_\theta(a^{(n)}, n, o) \big\rVert^2, \\[6pt] \nabla_x \log p_n(x \mid o) = -\frac{\mathbb{E}[\varepsilon \mid a^{(n)} = x, o]}{\sqrt{1 - \bar\alpha_n}} \end{gathered}" terms={[
                ["a", t("action sequence of the expert", "expert의 action sequence")],
                ["n", t("noise level, 1 to N", "noise 단계. 1 이상 N 이하")],
                ["\\bar\\alpha_n", t("fraction of the signal that remains at level n; it decreases toward 0", "단계 n에 남은 signal의 비율. 0을 향해 감소한다")],
                ["\\varepsilon", t("noise with distribution N(0, I)", "분포가 N(0, I)인 noise")],
                ["\\varepsilon_\\theta", t("new term: network that predicts the noise", "새로 추가된 항. noise를 예측하는 network")],
                ["p_n(x \\mid o)", t("density of the noisy actions at level n", "단계 n에서 noise가 섞인 action의 density")],
            ]}/>
            <T en={<p>
                The minimiser of this squared error is again a conditional mean, <M x="\mathbb{E}[\varepsilon \mid a^{(n)}, o]"/>. The last identity connects it to
                the distribution. The density is <M x="p_n(x) = \int p(a)\, \mathcal{N}(x;\, \sqrt{\bar\alpha_n} a,\, (1-\bar\alpha_n) I)\, da"/>, and
                differentiating the Gaussian gives the factor <M x="-(x - \sqrt{\bar\alpha_n} a)/(1-\bar\alpha_n) = -\varepsilon/\sqrt{1-\bar\alpha_n}"/>. Dividing
                by <M x="p_n(x)"/> turns the integral into the conditional expectation. The network thus learns the direction in which the density
                increases. Sampling starts from noise and removes a part of the predicted noise in each of several steps. Different starting values lead to
                different modes. The derivation of the sampling step is given on the{" "}
                <a href={`${RL}/diffusion_policy`}>Diffusion Policy</a> page of the reinforcement learning notes.
            </p>} ko={<p>
                이 squared error를 최소화하는 것도 조건부 평균 <M x="\mathbb{E}[\varepsilon \mid a^{(n)}, o]"/>이다. 마지막 식은 이를 분포와 연결한다. Density는{" "}
                <M x="p_n(x) = \int p(a)\, \mathcal{N}(x;\, \sqrt{\bar\alpha_n} a,\, (1-\bar\alpha_n) I)\, da"/>이고, Gaussian을 미분하면 계수{" "}
                <M x="-(x - \sqrt{\bar\alpha_n} a)/(1-\bar\alpha_n) = -\varepsilon/\sqrt{1-\bar\alpha_n}"/>이 나온다. 이를 <M x="p_n(x)"/>로 나누면 적분이 조건부 기댓값이
                된다. 즉 network는 density가 증가하는 방향을 학습한다. Sampling은 noise에서 시작하여 여러 step에 걸쳐 예측한 noise의 일부를 제거한다. 시작 값이 다르면 다른 mode에
                도달한다. Sampling step의 유도는 강화학습 노트의 <a href={`${RL}/diffusion_policy?lang=ko`}>Diffusion Policy</a> 페이지에 있다.
            </p>}/>

            <h3>Flow matching</h3>
            <T en={<p>
                π0 generates an action chunk by integrating a learned velocity field that transports noise to actions (Lipman et al., 2022; Black et al.,
                2024). Noise and action are joined by a straight line, and the network is trained on its velocity:
            </p>} ko={<p>
                π0는 noise를 action으로 옮기는 velocity field를 학습하고, 이를 적분하여 action chunk를 생성한다(Lipman et al., 2022; Black et al., 2024). Noise와 action을 직선으로
                잇고, network가 그 속도를 예측하도록 학습한다.
            </p>}/>
            <Equation x="\begin{gathered} a^{\tau} = \tau a + (1 - \tau)\, \varepsilon, \qquad \mathcal{L}(\theta) = \mathbb{E}_{(o,a),\, \tau,\, \varepsilon} \big\lVert v_\theta(a^{\tau}, \tau, o) - (a - \varepsilon) \big\rVert^2, \\[6pt] \frac{dx}{d\tau} = v_\theta(x, \tau, o),\;\; x(0) \sim \mathcal{N}(0, I) \end{gathered}" terms={[
                ["\\tau", t("new term: flow time; 0 is noise and 1 is the action", "새로 추가된 항. flow의 시간. 0이면 noise, 1이면 action")],
                ["a^{\\tau}", t("point on the line between noise and action", "noise와 action을 잇는 직선 위의 점")],
                ["\\varepsilon", t("noise with distribution N(0, I)", "분포가 N(0, I)인 noise")],
                ["v_\\theta", t("new term: velocity field given by the network", "새로 추가된 항. network가 출력하는 velocity field")],
                ["o", t("observation and instruction", "observation과 instruction")],
                ["x(\\tau)", t("generated action at flow time τ; x(1) is executed", "flow 시간 τ에서 생성 중인 action. x(1)을 실행한다")],
            ]}/>
            <Theorem title={t("flow matching generates the data distribution", "flow matching이 데이터 분포를 생성함")}>
                <T en={<p>
                    The minimiser of <M x="\mathcal{L}"/> is <M x="u(x, \tau) = \mathbb{E}[a - \varepsilon \mid a^{\tau} = x]"/> (with <M x="o"/> fixed). If the
                    differential equation <M x="dx/d\tau = u(x, \tau)"/> has unique solutions for <M x="\tau < 1"/>, then <M x="x(\tau)"/> has the
                    distribution of <M x="a^{\tau}"/> for all <M x="\tau < 1"/>. In the limit <M x="\tau \to 1"/> this is the distribution of the
                    expert's actions.
                </p>} ko={<p>
                    <M x="\mathcal{L}"/>을 최소화하는 것은 <M x="u(x, \tau) = \mathbb{E}[a - \varepsilon \mid a^{\tau} = x]"/>이다(<M x="o"/>는 고정). 미분방정식{" "}
                    <M x="dx/d\tau = u(x, \tau)"/>의 해가 <M x="\tau < 1"/>에서 유일하면, 모든 <M x="\tau < 1"/>에서 <M x="x(\tau)"/>는{" "}
                    <M x="a^{\tau}"/>와 같은 분포를 갖는다. <M x="\tau \to 1"/>의 극한은 expert action의 분포이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The first claim is the property of the squared error shown above. For the second, let <M x="\varphi"/> be a smooth test function. Since{" "}
                    <M x="da^{\tau}/d\tau = a - \varepsilon"/>, the chain rule and then conditioning on <M x="a^{\tau}"/> give
                </p>} ko={<p>
                    첫째 명제는 앞에서 보인 squared error의 성질이다. 둘째 명제를 위해 매끄러운 test function <M x="\varphi"/>를 두자.{" "}
                    <M x="da^{\tau}/d\tau = a - \varepsilon"/>이므로 chain rule을 적용한 뒤 <M x="a^{\tau}"/>로 조건을 주면 다음을 얻는다.
                </p>}/>
                <Equation x="\frac{d}{d\tau} \mathbb{E}\big[\varphi(a^{\tau})\big] = \mathbb{E}\big[ \nabla \varphi(a^{\tau})^{\top} (a - \varepsilon) \big] = \mathbb{E}\big[ \nabla \varphi(a^{\tau})^{\top} u(a^{\tau}, \tau) \big]" terms={[
                    ["\\varphi", t("smooth test function", "매끄러운 test function")],
                    ["u", t("conditional mean of the velocity", "속도의 조건부 평균")],
                    ["a^{\\tau}", t("point between noise and action", "noise와 action 사이의 점")],
                ]}/>
                <T en={<p>
                    For a solution of the differential equation, <M x="\frac{d}{d\tau}\mathbb{E}[\varphi(x)] = \mathbb{E}[\nabla\varphi(x)^{\top} u(x, \tau)]"/>.
                    The distributions of <M x="a^{\tau}"/> and <M x="x(\tau)"/> therefore satisfy the same evolution equation, the continuity equation
                    with field <M x="u"/>. They agree at <M x="\tau = 0"/>, where both are <M x="\mathcal{N}(0, I)"/>. Under the stated uniqueness they agree
                    for all <M x="\tau < 1"/>, and <M x="a^{\tau} \to a"/> as <M x="\tau \to 1"/>.
                </p>} ko={<p>
                    미분방정식의 해에 대해서도 <M x="\frac{d}{d\tau}\mathbb{E}[\varphi(x)] = \mathbb{E}[\nabla\varphi(x)^{\top} u(x, \tau)]"/>이다. 따라서{" "}
                    <M x="a^{\tau}"/>와 <M x="x(\tau)"/>의 분포는 같은 방정식, 즉 field가 <M x="u"/>인 continuity equation을 만족한다. <M x="\tau = 0"/>에서는 둘 다{" "}
                    <M x="\mathcal{N}(0, I)"/>로 같다. 해가 유일하므로 모든 <M x="\tau < 1"/>에서 두 분포가 같고, <M x="\tau \to 1"/>이면{" "}
                    <M x="a^{\tau} \to a"/>이다.
                </p>}/>
            </Proof>
            <Example title={t("two modes in one dimension", "1차원의 두 mode")}>
                <T en={<p>
                    Let the expert choose <M x="a = 1"/> or <M x="a = -1"/> with probability 1/2 each. Given <M x="a^{\tau} = x"/>, Bayes' rule with two
                    Gaussians of mean <M x="\pm\tau"/> and standard deviation <M x="1 - \tau"/> gives{" "}
                    <M x="\mathbb{E}[a \mid x] = \tanh(\tau x/(1-\tau)^2)"/>. Since <M x="\varepsilon = (x - \tau a)/(1-\tau)"/>, the velocity is{" "}
                    <M x="u(x, \tau) = \big(\tanh(\tau x/(1-\tau)^2) - x\big)/(1-\tau)"/>. Ten Euler steps of length 0.1, the number used by π0, give from
                    two starting values:
                </p>} ko={<p>
                    Expert가 <M x="a = 1"/>과 <M x="a = -1"/>을 각각 확률 1/2로 고른다고 하자. <M x="a^{\tau} = x"/>일 때 평균이 <M x="\pm\tau"/>, 표준편차가{" "}
                    <M x="1 - \tau"/>인 두 Gaussian에 Bayes' rule을 적용하면 <M x="\mathbb{E}[a \mid x] = \tanh(\tau x/(1-\tau)^2)"/>이다.{" "}
                    <M x="\varepsilon = (x - \tau a)/(1-\tau)"/>이므로 속도는{" "}
                    <M x="u(x, \tau) = \big(\tanh(\tau x/(1-\tau)^2) - x\big)/(1-\tau)"/>이다. π0와 같이 길이 0.1인 Euler step 열 번을 적용하면 두 시작 값에서 다음을 얻는다.
                </p>}/>
                <table>
                    <thead><tr><th><M x="\tau"/></th><th>0</th><th>0.2</th><th>0.4</th><th>0.6</th><th>0.8</th><th>0.9</th><th>1</th></tr></thead>
                    <tbody>
                        <tr><th><M x="x"/></th><td>0.300</td><td>0.244</td><td>0.210</td><td>0.251</td><td>0.580</td><td>0.790</td><td>1.000</td></tr>
                        <tr><th><M x="x"/></th><td>−1.200</td><td>−0.975</td><td>−0.834</td><td>−0.838</td><td>−0.918</td><td>−0.959</td><td>−1.000</td></tr>
                    </tbody>
                </table>
                <T en={<p>
                    At <M x="\tau = 0"/> the velocity is <M x="-x"/> and points to the mean. The decision for one mode is made later. For the exact flow
                    only the start <M x="x(0) = 0"/> leads to the mean 0, by symmetry.
                </p>} ko={<p>
                    <M x="\tau = 0"/>에서 속도는 <M x="-x"/>로 평균을 향한다. 어느 mode로 갈지는 그 뒤에 정해진다. 정확한 flow에서는 대칭성에 의해{" "}
                    <M x="x(0) = 0"/>에서 시작할 때만 평균 0에 도달한다.
                </p>}/>
            </Example>
            <T en={<p>
                In π0 the image and the instruction are processed once by a vision-language model of 3 billion parameters. The velocity is computed by a
                separate set of weights with 300 million parameters, called the action expert, which attends to the stored keys and values of the
                larger model. Only the small part is evaluated in each of the ten steps. Octo attaches a diffusion head of three layers to a transformer
                in the same spirit, and its authors compared output heads on the same model. The success rates were 83% with diffusion, 35% with the
                squared error and 18% with discretised actions (Octo Model Team, 2024). The ranking depends on the setting, however. Kim et al. (2025) fine-tuned
                OpenVLA with an L1 regression of whole chunks and obtained results comparable to diffusion. The L1 optimum is the
                conditional median, so the limitation for several modes remains.
            </p>} ko={<p>
                π0에서는 파라미터 30억 개의 vision-language model이 이미지와 instruction을 한 번 처리한다. Velocity는 action expert라 부르는 파라미터 3억 개의 별도 weight가 계산하며, 큰 모델이
                저장한 key와 value를 참조한다. 따라서 열 번의 step마다 작은 부분만 계산하면 된다. Octo도 비슷하게 transformer에 세 layer로 된 diffusion head를 붙인다. 저자들이 같은 모델에서
                출력 head를 비교한 결과 success rate는 diffusion 83%, squared error 35%, discretize한 action 18%였다(Octo Model Team, 2024). 그러나 이 순위는 조건에 따라
                달라진다. Kim et al.(2025)은 chunk 전체에 대한 L1 regression으로 OpenVLA를 fine-tuning하여 diffusion과 비슷한 결과를 얻었다. L1의 최적해는 조건부 median이므로 mode가
                여러 개일 때의 한계는 그대로 남는다.
            </p>}/>

            <h2>{t("Covariate Shift", "Covariate shift")}</h2>
            <T en={<p>
                A learned policy is trained on the states that the expert visits but acts on the states that it visits itself. A
                small error moves it to states that are absent from the data, where further errors become more likely. If the policy
                errs with probability{" "}
                <M x="\epsilon"/> on the expert's states, its expected cost over <M x="T"/> steps can grow quadratically (Ross et
                al., 2011):
            </p>} ko={<p>
                학습된 policy는 expert가 방문한 상태로 학습되었지만, 실제로는 자신이 방문한 상태에서 행동한다. 작은 오류가 데이터에 없는 상태로 이어지고, 그곳에서는 다시 오류가 날 가능성이
                커진다. Expert의 상태에서 policy가 확률 <M x="\epsilon"/>으로 틀리면, <M x="T"/> step에 걸친 기대 비용은 제곱으로 커질 수 있다(Ross et al.,
                2011).
            </p>}/>
            <Theorem title={t("compounding error of behaviour cloning", "behavior cloning의 compounding error")}>
                <T en={<p>
                    Let the expert <M x="\pi^*"/> be deterministic, let the cost of each step lie in <M x="[0, 1]"/>, and let <M x="\epsilon"/> be the
                    probability, averaged over the <M x="T"/> steps, that <M x="\hat\pi"/> deviates from <M x="\pi^*"/> in a state visited by the expert. Then
                </p>} ko={<p>
                    Expert <M x="\pi^*"/>가 deterministic이고 step마다 비용이 <M x="[0, 1]"/>에 있다고 하자. Expert가 방문한 상태에서 <M x="\hat\pi"/>가 <M x="\pi^*"/>와 다르게
                    행동할 확률을 <M x="T"/> step에 대해 평균한 값을 <M x="\epsilon"/>이라 하면 다음이 성립한다.
                </p>}/>
                <Equation x="J(\hat\pi) \le J(\pi^*) + T^2 \epsilon" terms={[
                    ["J(\\pi)", t("expected total cost of policy π over an episode", "policy π의 episode 전체 기대 비용")],
                    ["\\hat\\pi, \\pi^*", t("learned policy and expert", "학습된 policy와 expert")],
                    ["T", t("episode length", "episode 길이")],
                    ["\\epsilon", t("new term: error rate of the learned policy on the expert's state distribution", "새로 추가된 항. expert의 상태 분포에서 학습된 policy의 오류율")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Let <M x="\epsilon_s"/> be the error probability at step <M x="s"/> under the expert's distribution, so{" "}
                    <M x="\sum_s \epsilon_s = T\epsilon"/>. As long as <M x="\hat\pi"/> has made no error, it has taken the expert's actions. The probability
                    of reaching a state at step <M x="s"/> without an earlier error is therefore at most the probability that the expert reaches it, and the
                    probability that the first error occurs at step <M x="s"/> is at most <M x="\epsilon_s"/>. Before the first error the costs are those of the
                    expert's trajectories. From the first error on, each of the at most <M x="T - s + 1"/> remaining steps costs at most 1. Summing over the
                    step of the first error gives{" "}
                    <M x="J(\hat\pi) - J(\pi^*) \le \sum_{s=1}^{T} (T - s + 1)\, \epsilon_s \le T \sum_s \epsilon_s = T^2 \epsilon"/>.
                </p>} ko={<p>
                    Expert의 분포에서 step <M x="s"/>의 오류 확률을 <M x="\epsilon_s"/>라 하면 <M x="\sum_s \epsilon_s = T\epsilon"/>이다. 오류가 없는
                    동안 <M x="\hat\pi"/>는 expert와 같은 행동을 했다. 따라서 앞선 오류 없이 step <M x="s"/>에 어떤 상태에 도달할 확률은 expert가 그 상태에 도달할 확률을 넘지 않고, 첫 오류가
                    step <M x="s"/>에 일어날 확률은 <M x="\epsilon_s"/> 이하이다. 첫 오류 이전의 비용은 expert trajectory의 비용이다. 첫 오류 이후에는 많아야 <M x="T - s + 1"/>개의 step이
                    남고 각각의 비용은 1 이하이다. 첫 오류가 일어난 step에 대해 더하면{" "}
                    <M x="J(\hat\pi) - J(\pi^*) \le \sum_{s=1}^{T} (T - s + 1)\, \epsilon_s \le T \sum_s \epsilon_s = T^2 \epsilon"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The bound describes the worst case, in which the policy never recovers. If every step fails with probability <M x="\epsilon = 0.01"/>, all
                later steps then cost 1, and <M x="T = 100"/>, the expected cost is{" "}
                <M x="\sum_{t=1}^{100} (1 - 0.99^t) = 37.2"/>. If an error costs only its own step and the policy returns to the expert's path, it
                is <M x="T\epsilon = 1"/>. The difference lies in whether the policy has learned what to do after an error, which the expert's own trajectories
                do not show.
            </p>} ko={<p>
                이 bound는 policy가 한 번도 회복하지 못하는 최악의 경우를 나타낸다. Step마다 확률 <M x="\epsilon = 0.01"/>로 실패하고 이후의 모든 step의 비용이 1이라 하면,{" "}
                <M x="T = 100"/>일 때 기대 비용은 <M x="\sum_{t=1}^{100} (1 - 0.99^t) = 37.2"/>이다. 오류의 비용이 그 step에 그치고 policy가 expert의 경로로 돌아온다면 기대
                비용은 <M x="T\epsilon = 1"/>이다. 두 경우의 차이는 policy가 오류 이후의 행동을 배웠는지에 있으며, expert의 trajectory에는 그 정보가 없다.
            </p>}/>
            <T en={<p>
                DAgger removes the quadratic term by querying the expert on the states that the learned policy visits. DART instead
                injects noise while the demonstrations are recorded (Laskey et al., 2017). Here the executed action is random with
                probability 0.3, while the label is always the expert's action, so the data also contains recoveries from states
                slightly off the expert's path. The method assumes that the expert still acts correctly after the disturbance.
            </p>} ko={<p>
                DAgger는 학습된 policy가 방문한 상태에서 expert의 행동을 label로 받아 제곱 항을 없앤다. DART는 demonstration을 기록할 때 noise를 주입한다(Laskey
                et al., 2017). 여기서는 실행하는 행동을 확률 0.3으로 무작위로 바꾸고 label은 항상 expert의 행동으로 둔다. 그러면 데이터에 expert 경로에서 조금 벗어난
                상태에서 돌아오는 행동도 들어간다. 이 방법은 교란이 있은 뒤에도 expert가 올바르게 행동한다고 가정한다.
            </p>}/>

            <h2>{t("Action Chunking and Latency", "Action chunking과 latency")}</h2>
            <T en={<p>
                With action chunking the policy predicts the next <M x="H"/> actions at once and executes <M x="s \le H"/> of them before it observes
                again (Zhao et al., 2023). An episode of <M x="T"/> steps then contains <M x="T/s"/> decisions instead of <M x="T"/>. In the proof above a
                decision that fails with probability <M x="\epsilon"/> replaces a step, and the bound becomes{" "}
                <M x="T \cdot (T/s)\, \epsilon = T^2\epsilon/s"/>. The error rate of a whole chunk is larger than that of one action, and the policy cannot react
                during the <M x="s"/> steps. In the experiments of Zhao et al. the success rate rose from 1% without chunking to 44% with 100 actions
                per chunk and decreased slightly for longer chunks.
            </p>} ko={<p>
                Action chunking을 쓰는 policy는 앞으로의 action <M x="H"/>개를 한 번에 예측하고, 그중 <M x="s \le H"/>개를 실행한 뒤 다시 관찰한다(Zhao et al., 2023).{" "}
                <M x="T"/> step의 episode에서 결정 횟수는 <M x="T"/>가 아니라 <M x="T/s"/>가 된다. 위의 증명에서 step 대신 확률 <M x="\epsilon"/>으로 실패하는 결정을 세면 bound는{" "}
                <M x="T \cdot (T/s)\, \epsilon = T^2\epsilon/s"/>이 된다. 그러나 chunk 전체의 오류율은 action 하나의 오류율보다 크고, policy는 <M x="s"/> step 동안 상황에 반응할 수
                없다. Zhao et al.의 실험에서 success rate는 chunking이 없을 때 1%, chunk당 action이 100개일 때 44%였고, chunk가 더 길면 조금 감소했다.
            </p>}/>
            <T en={<p>
                At the boundary of two chunks the motion can jump. Temporal ensembling predicts a chunk at every step and averages all predictions that
                exist for the current step:
            </p>} ko={<p>
                두 chunk의 경계에서는 움직임이 끊길 수 있다. Temporal ensembling은 step마다 chunk를 예측하고, 현재 step에 대해 얻은 모든 예측을 평균한다.
            </p>}/>
            <Equation x="\bar a_t = \frac{\sum_{i} w_i\, \hat a_t^{(i)}}{\sum_i w_i}, \qquad w_i = e^{-m i}" terms={[
                ["\\hat a_t^{(i)}", t("i-th prediction for step t, i = 0 being the oldest", "step t에 대한 i번째 예측. i = 0이 가장 오래된 예측이다")],
                ["w_i", t("new term: weight of the prediction", "새로 추가된 항. 예측의 weight")],
                ["m", t("decay constant; a smaller value gives new observations more influence", "감쇠 상수. 작을수록 새 observation의 영향이 커진다")],
                ["\\bar a_t", t("executed action", "실행하는 action")],
            ]}/>
            <T en={<p>
                For the predictions 0.10, 0.20 and 0.40 (oldest first), <M x="m = 0.5"/> gives the weights 0.506, 0.307 and 0.186 and the action 0.187,
                and <M x="m = 0.01"/> gives almost equal weights and 0.232. An average is subject to the same objection as regression. If two chunks pass an
                obstacle on different sides, their mean does not pass it. Black et al. (2024) found that temporal ensembling reduced the performance
                of π0.
            </p>} ko={<p>
                오래된 순서로 예측이 0.10, 0.20, 0.40일 때 <M x="m = 0.5"/>이면 weight는 0.506, 0.307, 0.186이고 action은 0.187이다. <M x="m = 0.01"/>이면 weight가 거의 같고
                action은 0.232이다. 평균에는 regression과 같은 문제가 있다. 두 chunk가 장애물의 서로 다른 쪽으로 지나가면 그 평균은 장애물을 피하지 못한다. Black et al.(2024)은 temporal
                ensembling을 쓰면 π0의 성능이 떨어진다고 보고한다.
            </p>}/>
            <T en={<p>
                Chunks also bridge the computation time. Let the controller run with period <M x="\Delta t"/> and let the model need the
                time <M x="\delta"/>, that is <M x="d = \lfloor \delta/\Delta t \rfloor"/> controller steps (Black et al., 2025). To avoid a pause, the next chunk is
                computed while the current one is executed. A chunk computed from the observation at step <M x="t"/> arrives at step <M x="t + d"/>, and
                its first <M x="d"/> actions are already in the past. The next chunk is requested at step <M x="t + s"/>, arrives at <M x="t + s + d"/>, and must arrive
                before the current one ends at <M x="t + H"/>. Since one computation must finish before the next begins, the condition is
            </p>} ko={<p>
                Chunk는 계산 시간을 메우는 역할도 한다. Controller의 주기가 <M x="\Delta t"/>, 모델의 계산 시간이 <M x="\delta"/>이면 계산하는 동안{" "}
                <M x="d = \lfloor \delta/\Delta t \rfloor"/>개의 controller step이 지나간다(Black et al., 2025). 멈춤이 없으려면 현재 chunk를 실행하는 동안 다음 chunk를 계산해야 한다.
                Step <M x="t"/>의 observation으로 계산한 chunk는 step <M x="t + d"/>에 도착하며, 처음 <M x="d"/>개의 action은 이미 지난 시점의 것이다. 다음 chunk는 step{" "}
                <M x="t + s"/>에 요청하여 <M x="t + s + d"/>에 도착하고, 현재 chunk가 끝나는 <M x="t + H"/> 이전에 도착해야 한다. 한 계산이 끝난 뒤에 다음 계산을 시작할 수 있으므로 조건은 다음과
                같다.
            </p>}/>
            <Equation x="d \le s \le H - d" terms={[
                ["d", t("new term: inference delay in controller steps", "새로 추가된 항. controller step으로 나타낸 inference delay")],
                ["s", t("new term: execution horizon, steps between two requests", "새로 추가된 항. execution horizon. 두 요청 사이의 step 수")],
                ["H", t("number of actions in a chunk (prediction horizon)", "chunk의 action 수(prediction horizon)")],
            ]}/>
            <T en={<p>
                At 50 Hz the period is 20 ms. π0 needs 73 ms on the robot's own GPU, so <M x="d = 3"/>, and with <M x="H = 50"/> it executes 25 actions, during
                which the robot moves for 0.5 s without using a new image. OpenVLA produces about six single actions per second and cannot supply a 50 Hz
                controller. If the overlapping parts of two chunks disagree, switching at step <M x="t + d"/> causes a jump. Real-time chunking keeps the
                actions that will be executed during the computation fixed and generates the rest of the chunk consistently with them (Black et al., 2025).
            </p>} ko={<p>
                50 Hz에서 주기는 20 ms이다. π0는 로봇에 탑재한 GPU에서 73 ms가 걸리므로 <M x="d = 3"/>이다. <M x="H = 50"/> 중 action 25개를 실행하며, 그동안 로봇은 새 이미지를 쓰지
                않고 0.5초를 움직인다. OpenVLA는 1초에 action을 약 여섯 개 출력하므로 50 Hz controller에 충분하지 않다. 두 chunk의 겹치는 부분이 서로 다르면 step <M x="t + d"/>에서
                전환할 때 움직임이 끊긴다. Real-time chunking은 계산하는 동안 실행될 action을 고정하고, chunk의 나머지를 이와 일관되게 생성한다(Black et al., 2025).
            </p>}/>

            <Algorithm code={`def control(instruction):
    repeat at every control step:
        image ← camera
        H ← projector(image encoder(image))               # 1
        tokens ← instruction followed by "?"
        for slot in (x, y, gripper):
            z ← logits of the next token from decoder(H, tokens)
            a ← argmax of z over the action tokens of slot  # 2
            append a to tokens
        move by (Δx, Δy) and set the gripper              # 3`} steps={[
                {
                    en: "The image is encoded again at every step, so the policy reacts to the current scene.",
                    ko: "Step마다 이미지를 다시 encoding하므로 policy는 현재 장면에 따라 움직인다.",
                },
                {
                    en: "Only the action tokens that are valid for the slot are compared. The previous action tokens are part of the input.",
                    ko: "해당 자리에 허용되는 action token만 비교한다. 앞에서 정한 action token은 입력에 포함된다.",
                },
                {
                    en: "The action tokens are converted back to a displacement and a gripper command.",
                    ko: "Action token을 이동량과 gripper 명령으로 되돌린다.",
                },
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                The model below was initialised from the vision-language model and fine-tuned on 4,000 demonstrations (see Results).
                Choose a scene and an instruction and run it. The arm executes the decoded actions, and the model
                receives only the instruction and the camera image on the right.
            </p>} ko={<p>
                아래 모델은 vision-language model로 초기화하여 demonstration 4,000개로 fine-tuning했다(결과 절 참고). 장면과 instruction을 고른 뒤
                실행할 수 있다. 팔은 decode한 행동을 그대로 실행하며, 모델의 입력은 instruction과 오른쪽 카메라 이미지뿐이다.
            </p>}/>
            <VlaLab/>

            <h2>{t("Results", "결과")}</h2>
            <T en={<p>
                Four models were trained for 6,000 steps on 2,000 demonstrations in which no instruction names a cross, although
                crosses still appear in the scenes. They differ in the initialisation, random weights or the vision-language model,
                and in whether every step also trains on scene questions (co-fine-tuning). The word “cross” occurs in the captions
                and answers on which the vision-language model was trained. Table 1 reports the success rate over 200 new episodes
                for each group of instructions.
            </p>} ko={<p>
                모델 네 개를 demonstration 2,000개로 6,000 step 학습했다. Demonstration의 instruction에는 cross가 나오지 않지만, 장면에는 cross가
                계속 나온다. 네 모델은 initialization(random weight 또는 vision-language model)과, step마다 장면 질문 데이터도 함께
                학습하는지(co-fine-tuning)가 다르다. Vision-language model의 학습 데이터에는 “cross”라는 단어가 caption과 답에 나온다. 표 1은
                instruction 유형마다 새 episode 200개에서 측정한 success rate이다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Closed-loop success rate", "표 1. Closed-loop success rate")}</caption>
                <thead><tr><th>{t("initialisation", "initialization")}</th><th>co-fine-tuning</th><th>{t("instructions seen in training", "학습에 나온 instruction")}</th><th>{t("instructions naming a cross", "cross를 지정한 instruction")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("random", "무작위")}</th><td>{t("no", "없음")}</td><td>0.620</td><td>0.000</td></tr>
                    <tr><th>{t("random", "무작위")}</th><td>{t("yes", "있음")}</td><td>0.695</td><td>0.000</td></tr>
                    <tr><th>{t("vision-language model", "vision-language model")}</th><td>{t("no", "없음")}</td><td>0.870</td><td>0.030</td></tr>
                    <tr><th>{t("vision-language model", "vision-language model")}</th><td>{t("yes", "있음")}</td><td>0.830</td><td>0.015</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Initialising from the vision-language model raises the success rate on the instructions seen in training from 0.62 to
                0.87, in line with RT-2, where training from scratch performed very poorly even at 5B parameters. Among the failures
                of the two models without co-fine-tuning, 22 of 26 (initialised from the vision-language model) and 75 of 76 (random
                initialisation) pick up a different object. The failures come from grounding the instruction and not from the motion,
                and pretraining improves this grounding. The transfer to the unseen instruction does not appear in any configuration.
                The policies reach an object, but rarely the cross. RT-2 attributes its transfer to co-fine-tuning, which keeps the
                concepts of the pretrained model from being forgotten, and reports that the larger of its two backbones (55B rather
                than 5B) generalised better. With half a million parameters and a single phrasing of the robot task, co-fine-tuning
                here preserves the use of the word in answers, but the model does not use it to predict actions.
            </p>} ko={<p>
                Vision-language model로 초기화하면 학습에 나온 instruction의 success rate가 0.62에서 0.87로 높아진다. 이는 pretraining 없이 학습하면 5B
                파라미터에서도 성능이 매우 낮았다는 RT-2의 결과와 일치한다. Co-fine-tuning이 없는 두 모델의 실패 중 다른 물체를 집은 경우가 26회 중
                22회(vision-language model로 초기화), 76회 중 75회(random initialization)이다. 즉 실패의 원인은 이동이 아니라 instruction의
                grounding이며, pretraining은 이 grounding을 개선한다. 반면 학습에 없던 instruction으로의 transfer는 어떤 설정에서도 나타나지 않는다. Policy는
                물체에 다가가지만 cross를 고르는 경우는 드물다. RT-2는 transfer의 원인으로 pretrained model이 학습한 개념을 잊지 않게 하는 co-fine-tuning을
                들고, 두 backbone 중 큰 쪽(5B보다 55B)이 더 잘 일반화했다고 보고한다. 파라미터 50만 개와 한 가지 형식의 instruction만 쓰는 이 실험에서는,
                co-fine-tuning을 해도 “cross”에 대한 질문에 답하는 능력만 유지되고 그 단어가 행동 예측에 쓰이지는 않는다.
            </p>}/>
            <T en={<p>
                The model in the demo was initialised from the vision-language model and trained without co-fine-tuning for 8,000
                steps on 4,000 demonstrations that include every shape. It succeeds in 0.885 of 200 new episodes in 12.3 steps on
                average. Stored in int8 (0.57 MB instead of 2.1 MB), it reaches the same success rate on 100 episodes.
            </p>} ko={<p>
                Demo의 모델은 vision-language model로 초기화하고, 모든 도형을 포함한 demonstration 4,000개로 co-fine-tuning 없이 8,000 step
                학습했다. 새 episode 200개 중 0.885를 평균 12.3 step에 성공한다. int8로 저장하면(2.1 MB 대신 0.57 MB) 100개의 episode에서 같은
                success rate를 보인다.
            </p>}/>

            <h3>{t("Statistical uncertainty", "통계적 불확실성")}</h3>
            <T en={<p>
                A success rate <M x="\hat p"/> from <M x="n"/> independent episodes has the standard error <M x="\sqrt{\hat p(1-\hat p)/n}"/>. For the values
                0.870 and 0.830 in Table 1 with <M x="n = 200"/>, the difference is 0.040 with the standard error{" "}
                <M x="\sqrt{0.870 \cdot 0.130/200 + 0.830 \cdot 0.170/200} = 0.036"/>, so the table does not show an effect of co-fine-tuning on the instructions
                seen in training. The difference between 0.870 and 0.620 is six standard errors. These values cover the choice of episodes only. Each model was
                trained with one random seed. Evaluations on real robots often use far fewer episodes. For 9 successes in 10 trials the 95% Wilson
                interval is 0.60 to 0.98.
            </p>} ko={<p>
                독립적인 episode <M x="n"/>개에서 얻은 success rate <M x="\hat p"/>의 standard error는 <M x="\sqrt{\hat p(1-\hat p)/n}"/>이다. 표 1의 0.870과 0.830은{" "}
                <M x="n = 200"/>에서 차이가 0.040이고 그 standard error는{" "}
                <M x="\sqrt{0.870 \cdot 0.130/200 + 0.830 \cdot 0.170/200} = 0.036"/>이다. 따라서 이 표에서는 학습에 나온 instruction에 대한 co-fine-tuning의 효과를 확인할 수
                없다. 0.870과 0.620의 차이는 standard error의 여섯 배이다. 이 값은 episode의 선택에 따른 불확실성만 나타내며, 각 모델은 random seed 하나로 학습했다. 실제 로봇의 평가에서는
                episode의 수가 훨씬 적은 경우가 많다. 10회 중 9회 성공했을 때 95% Wilson interval은 0.60 이상 0.98 이하이다.
            </p>}/>

            <h3>{t("Error on the states of the expert and of the policy", "Expert의 상태와 policy의 상태에서의 오류")}</h3>
            <T en={<p>
                The covariate shift can be measured directly, because the scripted expert is defined in every state. For the demo model with int8 weights and
                200 new episodes, the action differs from that of the expert in 8.3% of the states that the expert visits and in 33.8% of the states
                that the policy visits itself. The second value counts failed episodes up to the limit of 40 steps, so states after an error have
                a large share. With <M x="\epsilon = 0.083"/> and <M x="T = 12"/>, the bound <M x="T^2\epsilon = 12"/> equals the largest possible cost and
                gives no information. The policy still succeeds in most episodes, since not every deviation is a failure. On the expert's states,
                3.5% of all actions differ by one pixel only, which the next step corrects. This share is the same on the policy's own states. The larger
                deviations increase from 4.8% to 30.2%.
            </p>} ko={<p>
                Scripted expert는 모든 상태에서 정의되므로 covariate shift를 직접 측정할 수 있다. int8 weight를 쓰는 demo 모델로 새 episode 200개를 측정한 결과, expert가 방문한 상태의
                8.3%, policy가 스스로 방문한 상태의 33.8%에서 action이 expert와 달랐다. 둘째 값에는 실패한 episode가 최대 40 step까지 포함되므로, 오류 이후의 상태가 큰 비중을
                차지한다. <M x="\epsilon = 0.083"/>, <M x="T = 12"/>이면 bound <M x="T^2\epsilon = 12"/>는 가능한 최대 비용과 같으므로 아무 정보도 주지 않는다. 그런데도 policy가
                대부분의 episode에서 성공하는 것은 모든 차이가 실패로 이어지지는 않기 때문이다. Expert의 상태에서 전체 action의 3.5%는 차이가 한 픽셀뿐이며, 이런 차이는 다음 step에서
                수정된다. 이 비율은 policy의 상태에서도 같다. 늘어나는 것은 그보다 큰 차이로, 4.8%에서 30.2%가 된다.
            </p>}/>

            <h2>{t("Representative Models", "대표적인 모델")}</h2>
            <T en={<p>
                Table 2 lists published models by the choices discussed above. The rates are those reported by the authors on their own hardware and are not
                directly comparable.
            </p>} ko={<p>
                표 2는 공개된 모델을 위에서 다룬 선택에 따라 정리한 것이다. 주기는 저자들이 각자의 hardware에서 보고한 값이므로 직접 비교할 수 없다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Action representation and control of published models", "표 2. 공개된 모델의 action 표현과 제어")}</caption>
                <thead><tr><th>{t("model", "모델")}</th><th>{t("backbone and size", "backbone과 크기")}</th><th>{t("action output", "action 출력")}</th><th>{t("actions per prediction", "예측당 action")}</th><th>{t("reported rate or time", "보고된 주기 또는 시간")}</th></tr></thead>
                <tbody>
                    <tr><th>RT-1 (2022)</th><td>EfficientNet-B3 + transformer, 35M</td><td>{t("11 dimensions, 256 bins", "11차원, 256 bin")}</td><td>1</td><td>3 Hz</td></tr>
                    <tr><th>RT-2 (2023)</th><td>PaLI-X 5B, 55B, PaLM-E 12B</td><td>{t("8 tokens, 256 bins", "token 8개, 256 bin")}</td><td>1</td><td>{t("1–3 Hz (55B), about 5 Hz (5B)", "1~3 Hz(55B), 약 5 Hz(5B)")}</td></tr>
                    <tr><th>Octo (2024)</th><td>{t("transformer, 27M or 93M", "transformer, 27M 또는 93M")}</td><td>{t("diffusion head, 20 steps", "diffusion head, 20 step")}</td><td>{t("chunk", "chunk")}</td><td>–</td></tr>
                    <tr><th>OpenVLA (2024)</th><td>Llama 2 7B, SigLIP + DINOv2</td><td>{t("256 bins between percentiles", "percentile 사이 256 bin")}</td><td>1</td><td>{t("about 6 Hz", "약 6 Hz")}</td></tr>
                    <tr><th>π0 (2024)</th><td>{t("PaliGemma 3B + action expert 300M", "PaliGemma 3B + action expert 300M")}</td><td>{t("flow matching, 10 steps", "flow matching, 10 step")}</td><td>50</td><td>{t("73 ms per chunk", "chunk당 73 ms")}</td></tr>
                    <tr><th>π0-FAST (2025)</th><td>{t("as π0, without action expert", "π0와 같음, action expert 없음")}</td><td>{t("DCT and BPE tokens, autoregressive", "DCT와 BPE token, autoregressive")}</td><td>{t("1 s", "1초")}</td><td>{t("about 750 ms per chunk", "chunk당 약 750 ms")}</td></tr>
                    <tr><th>OpenVLA-OFT (2025)</th><td>OpenVLA</td><td>{t("L1 regression in one pass", "한 번에 계산하는 L1 regression")}</td><td>{t("8 or 25", "8 또는 25")}</td><td>{t("25 Hz (ALOHA)", "25 Hz(ALOHA)")}</td></tr>
                    <tr><th>GR00T N1 (2025)</th><td>{t("Eagle-2 VLM, 2.2B in total", "Eagle-2 VLM, 전체 2.2B")}</td><td>{t("flow matching, 4 steps", "flow matching, 4 step")}</td><td>16</td><td>{t("63.9 ms per chunk", "chunk당 63.9 ms")}</td></tr>
                    <tr><th>π0.5 (2025)</th><td>VLM + action expert</td><td>{t("text subtask, then flow matching", "텍스트 subtask 이후 flow matching")}</td><td>{t("chunk", "chunk")}</td><td>50 Hz</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Two trends are visible. Newer models predict chunks, and most separate the slow vision-language part from a small action module. GR00T N1
                runs the former at 10 Hz and the latter at 120 Hz (NVIDIA, 2025). Tokens and continuous heads have also been combined. π0.5 is first
                trained with FAST tokens and later with flow matching, and it writes the next subtask as text before generating actions (Physical
                Intelligence, 2025).
            </p>} ko={<p>
                두 가지 경향이 나타난다. 최근 모델은 chunk를 예측하며, 대부분 느린 vision-language 부분과 작은 action module을 분리한다. GR00T N1은 앞부분을 10 Hz, 뒷부분을 120 Hz로
                실행한다(NVIDIA, 2025). Token과 연속적인 head를 함께 쓰기도 한다. π0.5는 먼저 FAST token으로, 이후에 flow matching으로 학습하며, action을 생성하기 전에 다음 subtask를 글로
                쓴다(Physical Intelligence, 2025).
            </p>}/>

            <h2>{t("Data and Embodiment", "데이터와 embodiment")}</h2>
            <T en={<p>
                Robot demonstrations must be recorded in real time, so data from different robots are combined. Open X-Embodiment collects data of many
                laboratories in one format (Open X-Embodiment Collaboration, 2023), and OpenVLA was trained on 970,000 of its trajectories. The robots differ in cameras,
                number of joints and meaning of the action, which may be a displacement of the end effector or a joint position. Normalisation per
                dataset makes the numbers comparable but not their physical meaning. Bin 200 of 256 denotes a displacement of 28 mm if the range is
                ±50 mm and 113 mm if it is ±200 mm. The policy must infer the embodiment from the image or from an explicit input. GR00T N1 therefore uses a
                separate encoder and decoder of states and actions for each embodiment.
            </p>} ko={<p>
                로봇 demonstration은 실시간으로 기록해야 하므로 여러 로봇의 데이터를 합쳐서 쓴다. Open X-Embodiment는 여러 연구실의 데이터를 한 형식으로 모았고(Open X-Embodiment
                Collaboration, 2023), OpenVLA는 그중 trajectory 970,000개로 학습했다. 로봇마다 카메라, joint의 수, action의 의미가 다르다. Action은 end effector의 이동량일 수도 있고 joint
                position일 수도 있다. 데이터셋마다 normalization을 적용하면 수의 크기는 비슷해지지만 물리적 의미는 같아지지 않는다. 256개 중 bin 200은 범위가 ±50 mm이면 28 mm, ±200
                mm이면 113 mm의 이동을 뜻한다. Policy는 이미지나 별도의 입력에서 embodiment를 알아내야 한다. 그래서 GR00T N1은 embodiment마다 state와 action의 encoder와 decoder를 따로
                둔다.
            </p>}/>
            <T en={<p>
                Training on vision-language data alongside robot data, called co-fine-tuning in RT-2, supplies concepts that the robot data lack. RT-2 does
                not acquire new motions in this way. Its skills remain within the distribution of the robot data. In the first training phase of π0.5, about
                97.6% of the examples came from sources other than mobile manipulators in homes. Demonstrations also limit the policy to the performance of
                the demonstrator. π*0.6 addresses this by further training on the robot's own experience and on corrections by an operator
                (Physical Intelligence, 2025b).
            </p>} ko={<p>
                로봇 데이터와 vision-language 데이터를 함께 학습하면 로봇 데이터에 없는 개념을 보충할 수 있으며, RT-2에서는 이를 co-fine-tuning이라 한다. 그러나 RT-2가 이 방법으로 새로운
                동작을 배우지는 않는다. 동작은 로봇 데이터의 분포 안에 머문다. π0.5의 첫 학습 단계에서는 데이터의 약 97.6%가 가정용 mobile manipulator가 아닌 출처에서 왔다. Demonstration으로만
                학습하면 policy의 성능이 시연자의 수준으로 제한된다. π*0.6은 로봇 자신의 경험과 조작자의 수정으로 추가 학습하여 이 문제를 다룬다(Physical Intelligence, 2025b).
            </p>}/>

            <h2>{t("Evaluation", "평가")}</h2>
            <T en={<p>
                The validation loss is a weak indicator, since it is computed on the states of the demonstrations. Li et al. (2024) confirmed that the
                action error correlates poorly with real performance. Policies are therefore executed. Real trials are slow and depend on the
                laboratory. Simulated benchmarks such as LIBERO (Liu et al., 2023) are reproducible, and SIMPLER matches the appearance and the
                controller of real setups so that the ranking of policies agrees with real trials (Li et al., 2024). A high score on a fixed benchmark does
                not imply robustness. On LIBERO-Plus, the success rate of OpenVLA fell from 76.5% to 1.1% when the camera viewpoint changed, and that
                of π0 from 94.2% to 6.6% for other initial robot states. Several models hardly reacted to changed instructions (Fei et al., 2025).
                An evaluation should therefore vary objects, camera, initial state and wording separately and report the number of episodes.
            </p>} ko={<p>
                Validation loss는 demonstration의 상태에서 계산하므로 성능을 잘 나타내지 못한다. Li et al.(2024)은 action 오차와 실제 성능의 상관이 낮음을 확인했다. 따라서 policy를 실제로
                실행하여 평가한다. 실제 로봇 실험은 느리고 실험실에 따라 조건이 다르다. LIBERO(Liu et al., 2023)와 같은 simulation benchmark는 재현할 수 있으며, SIMPLER는 실제 환경의 외관과
                controller에 맞추어 policy의 순위가 실제 실험과 일치하게 한다(Li et al., 2024). 그러나 고정된 benchmark에서 점수가 높다고 해서 robust한 것은 아니다. LIBERO-Plus에서 카메라
                시점을 바꾸면 OpenVLA의 success rate는 76.5%에서 1.1%로, 로봇의 초기 상태를 바꾸면 π0의 success rate는 94.2%에서 6.6%로 떨어졌다. Instruction을 바꾸어도 거의
                반응하지 않는 모델도 있었다(Fei et al., 2025). 따라서 평가에서는 물체, 카메라, 초기 상태, 표현을 각각 따로 바꾸고 episode의 수를 함께 보고해야 한다.
            </p>}/>

            <h2>{t("Safety and Limitations", "안전과 한계")}</h2>
            <T en={<ul>
                <li><strong>No guarantee on the output.</strong> The policy is a learned function. Neither the likelihood objective nor the flow
                    matching objective contains a constraint on speed, force or distance to people, and the output outside the training distribution is
                    not predictable. Limits on joint range, velocity and force, collision checks and an emergency stop must be enforced by a separate
                    controller that does not depend on the model.</li>
                <li><strong>Sensitivity to the input.</strong> Wang et al. (2024) reduced the success rate in simulated tasks by up to 100% with a small coloured
                    pattern in the view of the camera.</li>
                <li><strong>Open-loop intervals.</strong> During the execution of a chunk the policy does not react to a person or to a slipping object. The
                    longest reaction time is about <M x="(s + d)\,\Delta t"/>. For a contact this must be handled by a faster controller.</li>
                <li><strong>Scope of this experiment.</strong> The environment is fully observed from one fixed camera, actions are planar, and the expert makes
                    no errors. Every component was trained on the same four colours and shapes. The results show the mechanism and not the performance of
                    large models.</li>
            </ul>} ko={<ul>
                <li><strong>출력에 대한 보장이 없다.</strong> Policy는 학습된 함수이다. Likelihood 목적 함수에도 flow matching 목적 함수에도 속도, 힘, 사람과의 거리에 대한 제약이 없으며,
                    학습 분포 밖에서의 출력은 예측할 수 없다. Joint 범위, 속도, 힘의 제한과 collision check, emergency stop은 모델에 의존하지 않는 별도의 controller가 맡아야 한다.</li>
                <li><strong>입력에 대한 민감도.</strong> Wang et al.(2024)은 카메라 시야에 작은 무늬를 두어 simulation task의 success rate를 최대 100% 떨어뜨렸다.</li>
                <li><strong>Open-loop 구간.</strong> Chunk를 실행하는 동안 policy는 사람이나 미끄러지는 물체에 반응하지 않는다. 가장 긴 반응 시간은 약 <M x="(s + d)\,\Delta t"/>이다.
                    접촉은 더 빠른 controller가 처리해야 한다.</li>
                <li><strong>실험의 범위.</strong> 이 환경은 고정된 카메라 하나로 fully observed이고, 행동은 평면 위의 이동이며, expert에는 오류가 없다. 모든 부분을 같은 네 가지 색과 도형으로
                    학습했다. 따라서 이 결과는 원리를 보여 줄 뿐 큰 모델의 성능을 나타내지 않는다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/action/vla.py", code: policy}, {path: "python/ai/action/tabletop.py", code: tabletop},
                {path: "document/src/engine/vla.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>A. Brohan et al., <a href="https://arxiv.org/abs/2212.06817">RT-1: Robotics Transformer for Real-World Control at Scale</a>, 2022.</li>
                <li>A. Brohan et al., <a href="https://arxiv.org/abs/2307.15818">RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control</a>, 2023.</li>
                <li>M. J. Kim et al., <a href="https://arxiv.org/abs/2406.09246">OpenVLA: An Open-Source Vision-Language-Action Model</a>, 2024.</li>
                <li>K. Black et al., <a href="https://arxiv.org/abs/2410.24164">π0: A Vision-Language-Action Flow Model for General Robot Control</a>, 2024.</li>
                <li>K. Pertsch et al., <a href="https://arxiv.org/abs/2501.09747">FAST: Efficient Action Tokenization for Vision-Language-Action Models</a>, 2025.</li>
                <li>M. J. Kim, C. Finn, P. Liang, <a href="https://arxiv.org/abs/2502.19645">Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success</a>, 2025.</li>
                <li>Physical Intelligence, <a href="https://arxiv.org/abs/2504.16054">π0.5: a Vision-Language-Action Model with Open-World Generalization</a>, 2025.</li>
                <li>Physical Intelligence, <a href="https://arxiv.org/abs/2511.14759">π*0.6: a VLA That Learns From Experience</a>, 2025b.</li>
                <li>NVIDIA, <a href="https://arxiv.org/abs/2503.14734">GR00T N1: An Open Foundation Model for Generalist Humanoid Robots</a>, 2025.</li>
                <li>K. Black, M. Y. Galliker, S. Levine, <a href="https://arxiv.org/abs/2506.07339">Real-Time Execution of Action Chunking Flow Policies</a>, 2025.</li>
                <li>Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le, <a href="https://arxiv.org/abs/2210.02747">Flow Matching for Generative Modeling</a>, 2022.</li>
                <li>J. Ho, A. Jain, P. Abbeel, <a href="https://arxiv.org/abs/2006.11239">Denoising Diffusion Probabilistic Models</a>, 2020.</li>
                <li>Octo Model Team, <a href="https://arxiv.org/abs/2405.12213">Octo: An Open-Source Generalist Robot Policy</a>, 2024.</li>
                <li>T. Z. Zhao et al., <a href="https://arxiv.org/abs/2304.13705">Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware</a>, 2023.</li>
                <li>C. Chi et al., <a href="https://arxiv.org/abs/2303.04137">Diffusion Policy: Visuomotor Policy Learning via Action Diffusion</a>, 2023.</li>
                <li>S. Ross, G. J. Gordon, J. A. Bagnell, <a href="https://arxiv.org/abs/1011.0686">A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning</a>, 2011.</li>
                <li>M. Laskey et al., <a href="https://arxiv.org/abs/1703.09327">DART: Noise Injection for Robust Imitation Learning</a>, 2017.</li>
                <li>Open X-Embodiment Collaboration, <a href="https://arxiv.org/abs/2310.08864">Open X-Embodiment: Robotic Learning Datasets and RT-X Models</a>, 2023.</li>
                <li>X. Li et al., <a href="https://arxiv.org/abs/2405.05941">Evaluating Real-World Robot Manipulation Policies in Simulation</a>, 2024.</li>
                <li>B. Liu et al., <a href="https://arxiv.org/abs/2306.03310">LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning</a>, 2023.</li>
                <li>S. Fei et al., <a href="https://arxiv.org/abs/2510.13626">LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models</a>, 2025.</li>
                <li>T. Wang et al., <a href="https://arxiv.org/abs/2411.13587">Exploring the Adversarial Vulnerabilities of Vision-Language-Action Models in Robotics</a>, 2024.</li>
            </ul>
        </>
    )
}

export default Vla
