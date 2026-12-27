import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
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
                RT-2 and OpenVLA use 256 bins per dimension (Kim et al., 2024). Other designs avoid per-step tokens. FAST compresses a chunk of
                actions with a discrete cosine transform before tokenising (Pertsch et al., 2025), and π0 generates continuous action chunks with
                flow matching in a separate action expert (Black et al., 2024). Diffusion Policy generates actions by iterative denoising
                (Chi et al., 2023), and Octo attaches such a diffusion head to a transformer trained on many robots (Octo Model Team, 2024).
                Predicting a chunk of future actions at once also reduces the
                number of decisions per episode (Zhao et al., 2023).
            </p>} ko={<p>
                RT-2와 OpenVLA는 차원마다 256개의 bin을 쓴다(Kim et al., 2024). Step마다 token을 쓰지 않는 구조도 있다. FAST는 action chunk를
                discrete cosine transform(DCT)으로 압축한 뒤 token으로 바꾸고(Pertsch et al., 2025), π0는 별도의 action expert에서 flow
                matching으로 연속적인 action chunk를 생성한다(Black et al., 2024). Diffusion Policy는 noise를 반복해서 제거하여 행동을 생성하고(Chi
                et al., 2023), Octo는 여러 로봇의 데이터로 학습한 transformer에 이러한 diffusion head를 붙인다(Octo Model Team, 2024). 앞으로의
                행동 여러 개를 한 번에 예측하면 episode당 결정 횟수도 줄어든다(Zhao et al., 2023).
            </p>}/>

            <h2>{t("Covariate Shift", "Covariate shift")}</h2>
            <T en={<p>
                A learned policy is trained on the states that the expert visits but acts on the states that it visits itself. A
                small error moves it to states that are absent from the data, where further errors become more likely. If the policy
                errs with probability{" "}
                <M x="\epsilon"/> on the expert's states, its expected cost over <M x="T"/> steps can grow quadratically (Ross et
                al., 2011):
            </p>} ko={<p>
                학습된 정책은 expert가 방문한 상태로 학습되었지만, 실제로는 자신이 방문한 상태에서 행동한다. 작은 오류가 데이터에 없는 상태로 이어지고, 그곳에서는 다시 오류가 날 가능성이
                커진다. Expert의 상태에서 정책이 확률 <M x="\epsilon"/>으로 틀리면, <M x="T"/> step에 걸친 기대 비용은 제곱으로 커질 수 있다(Ross et al.,
                2011).
            </p>}/>
            <Equation x="J(\hat\pi) \le J(\pi^*) + T^2 \epsilon" terms={[
                ["J(\\pi)", t("expected total cost of policy π over an episode", "정책 π의 episode 전체 기대 비용")],
                ["\\hat\\pi, \\pi^*", t("learned policy and expert", "학습된 정책과 expert")],
                ["T", t("episode length", "episode 길이")],
                ["\\epsilon", t("new term: error rate of the learned policy on the expert's state distribution", "새로 추가된 항. expert의 상태 분포에서 학습된 정책의 오류율")],
            ]}/>
            <T en={<p>
                DAgger removes the quadratic term by querying the expert on the states that the learned policy visits. DART instead
                injects noise while the demonstrations are recorded (Laskey et al., 2017). Here the executed action is random with
                probability 0.3, while the label is always the expert's action, so the data also contains recoveries from states
                slightly off the expert's path.
            </p>} ko={<p>
                DAgger는 학습된 정책이 방문한 상태에서 expert의 행동을 label로 받아 제곱 항을 없앤다. DART는 demonstration을 기록할 때 noise를 주입한다(Laskey
                et al., 2017). 여기서는 실행하는 행동을 확률 0.3으로 무작위로 바꾸고 label은 항상 expert의 행동으로 둔다. 그러면 데이터에 expert 경로에서 조금 벗어난
                상태로부터 돌아오는 행동도 들어간다.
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
                Vision-language model로 초기화하면 학습에 나온 instruction의 success rate가 0.62에서 0.87로 높아진다. 이는 처음부터 학습하면 5B
                파라미터에서도 성능이 매우 낮았다는 RT-2의 결과와 일치한다. Co-fine-tuning이 없는 두 모델의 실패 중 다른 물체를 집은 경우가 26회 중
                22회(vision-language model로 초기화), 76회 중 75회(random initialization)이다. 즉 실패의 원인은 이동이 아니라 instruction의
                grounding이며, pretraining은 이 grounding을 개선한다. 반면 학습에 없던 instruction으로의 transfer는 어떤 설정에서도 나타나지 않는다. 정책은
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

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                The environment is fully observed from one fixed camera, actions are planar, and the expert makes no errors. Real
                VLAs are trained on hundreds of thousands of teleoperated episodes from many robots (Open X-Embodiment Collaboration,
                2023), handle continuous high-frequency control, and still fail on contact-rich tasks and unseen environments.
                Decoding a few tokens per step from a large model also limits the control rate, which motivates action chunking and
                separate action experts.
            </p>} ko={<p>
                이 환경은 고정된 카메라 하나로 fully observed이고, 행동은 평면 위의 이동이며, expert에는 오류가 없다. 실제 VLA는 여러 로봇에서 teleoperation으로 모은
                수십만 개의 episode로 학습하고(Open X-Embodiment Collaboration, 2023), 연속적인 high-frequency control을 다루지만,
                contact-rich task나 학습에 없던 환경에서는 여전히 실패한다. 또한 큰 모델에서 step마다 token 여러 개를 decode하면 control rate가 제한되며, 이것이
                action chunking과 별도의 action expert를 쓰는 이유이다.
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
