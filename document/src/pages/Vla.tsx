import {T, useTr} from "../i18n"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import VlaLab from "../views/VlaLab"
import tabletop from "../../../python/ai/action/tabletop.py?raw"
import policy from "../../../python/ai/action/vla.py?raw"
import typescript from "../engine/vla.ts?raw"

const Vla = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A vision-language-action model (VLA) maps a camera image and an instruction to robot actions. RT-2 showed that this can be done
                without a new architecture (Brohan et al., 2023). The actions are written as tokens, added to the vocabulary of a pretrained
                vision-language model, and the model is fine-tuned on robot demonstrations. This page applies the same recipe to the
                vision-language model of the previous page and a simulated arm, and measures what the pretraining contributes.
            </p>} ko={<p>
                VLA(vision-language-action model)는 카메라 이미지와 지시를 로봇의 행동으로 바꾼다. RT-2는 새로운 구조 없이 이것이 가능함을
                보였다(Brohan et al., 2023). 행동을 token으로 쓰고, 이를 pretrained vision-language model의 vocabulary에 추가한 뒤, 로봇 시연
                데이터로 fine-tuning한다. 이 페이지에서는 앞 페이지의 vision-language model과 모의 로봇 팔에 같은 방법을 적용하고, 사전학습이
                무엇을 기여하는지 측정한다.
            </p>}/>

            <h2>{t("Task and Demonstrations", "과제와 시연")}</h2>
            <T en={<p>
                The table is the scene world of the previous page seen from above. A gripper moves in the image plane and appears in the camera
                image as a white outline when open and a white square when closed. An instruction names one object and an empty cell, for
                example “put the blue cross at the bottom left”. A scripted expert moves to the object by at most three pixels per axis and step,
                closes, carries the object to the centre of the cell and opens. An episode succeeds if the object is released in the named cell
                within 40 steps. The expert needs 12.2 steps on average.
            </p>} ko={<p>
                탁자는 앞 페이지의 장면 세계를 위에서 본 것이다. 집게는 이미지 평면에서 움직이며, 카메라 이미지에서 열렸을 때는 흰 테두리, 닫혔을
                때는 흰 사각형으로 보인다. 지시는 물체 하나와 비어 있는 칸 하나를 지정한다. 예를 들면 “put the blue cross at the bottom left”이다.
                규칙으로 움직이는 전문가는 step마다 축별로 최대 3픽셀씩 물체로 이동하고, 집게를 닫고, 물체를 칸의 중심으로 옮긴 뒤 연다.
                물체를 40 step 안에 지정한 칸에 내려놓으면 성공이다. 전문가는 평균 12.2 step이 걸린다.
            </p>}/>

            <h2>{t("Actions as Tokens", "행동의 token화")}</h2>
            <T en={<p>
                Each action has three components, the moves along x and y and the gripper command. Each component is discretised and written as
                one token, so the vocabulary grows by sixteen tokens: x−3 … x+3, y−3 … y+3, open and close. The model is trained by behaviour
                cloning, that is, by maximising the likelihood of the expert's tokens:
            </p>} ko={<p>
                행동은 세 성분, 즉 x 이동, y 이동, 집게 명령으로 이루어진다. 각 성분을 이산화하여 token 하나로 쓰므로 vocabulary는 16개 늘어난다.
                x−3 … x+3, y−3 … y+3, open, close이다. 모델은 behavior cloning, 즉 전문가 token의 likelihood를 최대화하여 학습한다.
            </p>}/>
            <Equation x="\mathcal{L}(\theta) = -\sum_{(o, \ell, a) \in \mathcal{D}} \sum_{k=1}^{3} \log p_\theta\big(a_k \mid o, \ell, a_{<k}\big)" terms={[
                ["o", t("camera image, 32×32 pixels", "카메라 이미지. 32×32 픽셀")],
                ["\\ell", t("instruction", "지시")],
                ["a_k", t("new term: k-th action token of the expert, x move, y move and gripper", "새로 추가된 항. 전문가 행동의 k번째 token. x 이동, y 이동, 집게")],
                ["\\mathcal{D}", t("demonstration data, pairs of states and expert actions", "시연 데이터. 상태와 전문가 행동의 쌍")],
                ["p_\\theta", t("the decoder's next-token distribution, restricted at decoding time to the tokens of the slot", "decoder의 다음 token 분포. decode할 때는 해당 슬롯의 token으로 제한한다")],
            ]}/>
            <T en={<p>
                RT-2 and OpenVLA use 256 bins per dimension (Kim et al., 2024). Other designs avoid per-step tokens. FAST compresses a chunk of
                actions with a discrete cosine transform before tokenising (Pertsch et al., 2025), and π0 generates continuous action chunks with
                flow matching in a separate action expert (Black et al., 2024). Diffusion Policy generates actions by iterative denoising
                (Chi et al., 2023), and Octo attaches such a diffusion head to a transformer trained on many robots (Octo Model Team, 2024).
                Predicting a chunk of future actions at once also reduces the
                number of decisions per episode (Zhao et al., 2023).
            </p>} ko={<p>
                RT-2와 OpenVLA는 차원마다 256개의 구간을 쓴다(Kim et al., 2024). Step마다 token을 쓰지 않는 구조도 있다. FAST는 여러 step의 행동을
                이산 코사인 변환으로 압축한 뒤 token으로 바꾸고(Pertsch et al., 2025), π0는 별도의 action expert에서 flow matching으로 연속
                행동열을 생성한다(Black et al., 2024). Diffusion Policy는 잡음을 반복해서 제거하여 행동을 생성하고(Chi et al., 2023), Octo는
                여러 로봇의 데이터로 학습한 transformer에 이러한 diffusion head를 붙인다(Octo Model Team, 2024). 앞으로의 행동 여러 개를 한 번에 예측하면 에피소드당 결정 횟수도 줄어든다(Zhao et al., 2023).
            </p>}/>

            <h2>{t("Covariate Shift", "Covariate shift")}</h2>
            <T en={<p>
                A cloned policy is trained on the states that the expert visits but acts on the states that it visits itself. A small error moves
                it to states that are absent from the data, where further errors become more likely. If the policy errs with probability{" "}
                <M x="\epsilon"/> on the expert's states, its expected cost over <M x="T"/> steps can grow quadratically (Ross et al., 2011):
            </p>} ko={<p>
                복제한 정책은 전문가가 방문한 상태로 학습하지만, 실제로는 자신이 방문한 상태에서 행동한다. 작은 오류가 데이터에 없는 상태로
                이어지고, 그곳에서는 다시 오류가 날 가능성이 커진다. 전문가의 상태에서 정책이 확률 <M x="\epsilon"/>으로 틀리면, <M x="T"/> step에
                걸친 기대 비용은 제곱으로 커질 수 있다(Ross et al., 2011).
            </p>}/>
            <Equation x="J(\hat\pi) \le J(\pi^*) + T^2 \epsilon" terms={[
                ["J(\\pi)", t("expected total cost of policy π over an episode", "정책 π의 에피소드 전체 기대 비용")],
                ["\\hat\\pi, \\pi^*", t("cloned policy and expert", "복제한 정책과 전문가")],
                ["T", t("episode length", "에피소드 길이")],
                ["\\epsilon", t("new term: error rate of the cloned policy on the expert's state distribution", "새로 추가된 항. 전문가의 상태 분포에서 복제한 정책의 오류율")],
            ]}/>
            <T en={<p>
                DAgger removes the quadratic term by querying the expert on the learner's states. A cheaper remedy injects noise while the
                demonstrations are recorded (Laskey et al., 2017). Here the executed action is random with probability 0.3, while the label is
                always the expert's action, so the data also contains recoveries from states slightly off the expert's path.
            </p>} ko={<p>
                DAgger는 학습자가 방문한 상태에서 전문가에게 다시 물어 제곱 항을 없앤다. 더 간단한 방법은 시연을 기록할 때 잡음을 넣는
                것이다(Laskey et al., 2017). 여기서는 실행하는 행동을 확률 0.3으로 무작위로 바꾸고 label은 항상 전문가의 행동으로 둔다. 그러면
                데이터에 전문가 경로에서 조금 벗어난 상태로부터 돌아오는 행동도 들어간다.
            </p>}/>

            <h2>Demo</h2>
            <T en={<p>
                The model below started from the vision-language model and was fine-tuned on 4,000 demonstrations (see Results). Choose a scene and an instruction and run it. The arm executes the decoded actions, and the camera image
                on the right is the only input of the model.
            </p>} ko={<p>
                아래 모델은 vision-language model에서 시작하여 시연 4,000개로 fine-tuning했다(결과 절 참고).
                장면과 지시를 고른 뒤 실행할 수 있다. 팔은 decode한 행동을 그대로 실행하며, 오른쪽 카메라 이미지가 모델의 유일한 입력이다.
            </p>}/>
            <VlaLab/>

            <h2>{t("Results", "결과")}</h2>
            <T en={<p>
                Four models were trained for 6,000 steps on 2,000 demonstrations in which no instruction names a cross, although crosses
                still appear in the scenes. They differ in the starting point, random weights or the vision-language model, and in whether
                every step also trains on scene questions (co-fine-tuning). The vision-language model has seen the word “cross” in captions
                and answers. Table 1 reports the success rate over 200 new episodes for each group of instructions.
            </p>} ko={<p>
                모델 네 개를 시연 2,000개로 6,000 step 학습했다. 시연에서는 cross를 지시하지 않지만, 장면에는 cross가 계속 나온다. 네 모델은
                시작점(무작위 weight 또는 vision-language model)과, step마다 장면 질문 데이터도 함께 학습하는지(co-fine-tuning)가 다르다.
                Vision-language model은 설명문과 답에서 “cross”라는 단어를 보았다. 표 1은 지시 유형마다 새 에피소드 200개에서 잰 성공률이다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Closed-loop success rate", "표 1. 닫힌 고리 성공률")}</caption>
                <thead><tr><th>{t("start", "시작점")}</th><th>co-fine-tuning</th><th>{t("instructions seen in training", "학습에 나온 지시")}</th><th>{t("instructions naming a cross", "cross를 지시")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("random", "무작위")}</th><td>{t("no", "없음")}</td><td>0.620</td><td>0.000</td></tr>
                    <tr><th>{t("random", "무작위")}</th><td>{t("yes", "있음")}</td><td>0.695</td><td>0.000</td></tr>
                    <tr><th>{t("vision-language model", "vision-language model")}</th><td>{t("no", "없음")}</td><td>0.870</td><td>0.030</td></tr>
                    <tr><th>{t("vision-language model", "vision-language model")}</th><td>{t("yes", "있음")}</td><td>0.830</td><td>0.015</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Starting from the vision-language model raises the success rate on the instructions seen in training from 0.62 to 0.87, in
                line with RT-2, where training from scratch performed very poorly even at 5B parameters. Among the failures of the two models
                without co-fine-tuning, 22 of 26 (vision-language start) and 75 of 76 (random start) pick up a different object. The models
                fail to ground the instruction rather than to move, and grounding is what the pretraining supplies. The transfer to the unseen instruction does
                not appear in any configuration. The policies reach an object, but rarely the cross. RT-2 attributes its transfer to
                co-fine-tuning, which keeps the concepts of the pretrained model from being forgotten, and reports that the larger of its two
                backbones (55B rather than 5B) generalised better. With half a million parameters and a single phrasing of the robot task,
                the co-trained questions here keep the word meaningful for answering, but the model does not connect it to the action pathway.
            </p>} ko={<p>
                Vision-language model에서 시작하면 학습에 나온 지시의 성공률이 0.62에서 0.87로 오른다. 이는 처음부터 학습하면 5B 파라미터에서도
                성능이 매우 낮았다는 RT-2의 결과와 같은 방향이다. Co-fine-tuning이 없는 두 모델의 실패 중 다른 물체를 집은 경우가 26회 중
                22회(vision-language model에서 시작), 76회 중 75회(무작위에서 시작)이다. 즉 모델은 움직임이 아니라 지시의 grounding에서
                실패하며, 사전학습이 제공하는 것이 바로 이 grounding이다. 반면 학습에 없던 지시로의 전이는 어떤 설정에서도 나타나지 않는다. 정책은 물체에 다가가지만 cross를 고르는 경우는
                드물다. RT-2는 전이의 원인을 사전학습 모델의 개념이 잊히지 않게 하는 co-fine-tuning에서 찾고, 두 backbone 중 큰 쪽(5B보다 55B)이
                더 잘 일반화했다고 보고한다. 파라미터 50만 개와 한 가지 형식의 로봇 지시만 있는 이 실험에서는, 함께 학습한 질문이 답을 낼 때의
                단어 의미는 유지하지만 모델이 그것을 행동 경로에 연결하지는 못한다.
            </p>}/>
            <T en={<p>
                The model in the demo started from the vision-language model and was trained without co-fine-tuning for 8,000 steps on 4,000
                demonstrations that include every shape. It succeeds in 0.885 of 200 new episodes in 12.3 steps on average. Stored in int8
                (0.57 MB instead of 2.1 MB), it reaches the same success rate on 100 episodes.
            </p>} ko={<p>
                Demo의 모델은 vision-language model에서 시작하여, 모든 도형을 포함한 시연 4,000개로 co-fine-tuning 없이 8,000 step 학습했다. 새
                에피소드 200개 중 0.885를 평균 12.3 step에 성공한다. int8로 저장하면(2.1 MB 대신 0.57 MB) 100개의 에피소드에서 같은 성공률을
                보인다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                This world is observed fully from one fixed camera, actions are planar, and the expert is perfect. Real VLAs are trained on
                hundreds of thousands of teleoperated episodes from many robots (Open X-Embodiment Collaboration, 2023), handle continuous
                high-frequency control, and still fail on contact-rich tasks and unseen environments. Decoding a few tokens per step from a large
                model also limits the control rate, which motivates action chunking and separate action experts.
            </p>} ko={<p>
                이 세계는 고정된 카메라 하나로 완전히 관측되고, 행동은 평면 안에 있으며, 전문가는 완벽하다. 실제 VLA는 여러 로봇에서 원격 조종으로
                모은 수십만 개의 에피소드로 학습하고(Open X-Embodiment Collaboration, 2023), 연속적이고 빠른 제어를 다루며, 그래도 접촉이 많은
                작업이나 처음 보는 환경에서는 실패한다. 또한 큰 모델에서 step마다 token 여러 개를 decode하면 제어 주기가 제한되며, 이것이 action
                chunking과 별도의 action expert를 쓰는 이유이다.
            </p>}/>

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
                <li>Octo Model Team, <a href="https://arxiv.org/abs/2405.12213">Octo: An Open-Source Generalist Robot Policy</a>, 2024.</li>
                <li>T. Z. Zhao et al., <a href="https://arxiv.org/abs/2304.13705">Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware</a>, 2023.</li>
                <li>C. Chi et al., <a href="https://arxiv.org/abs/2303.04137">Diffusion Policy: Visuomotor Policy Learning via Action Diffusion</a>, 2023.</li>
                <li>S. Ross, G. J. Gordon, J. A. Bagnell, <a href="https://arxiv.org/abs/1011.0686">A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning</a>, 2011.</li>
                <li>M. Laskey et al., <a href="https://arxiv.org/abs/1703.09327">DART: Noise Injection for Robust Imitation Learning</a>, 2017.</li>
                <li>Open X-Embodiment Collaboration, <a href="https://arxiv.org/abs/2310.08864">Open X-Embodiment: Robotic Learning Datasets and RT-X Models</a>, 2023.</li>
            </ul>
        </>
    )
}

export default Vla
