import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import FlowLab from "../views/FlowLab"
import planar from "../../../python/ai/generative/planar.py?raw"
import python from "../../../python/ai/generative/flow.py?raw"
import typescript from "../engine/flow.ts?raw"

const FlowMatching = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                Flow matching learns a velocity field that transports noise to data. The network is trained by regression on the velocity of simple paths between noise and data, without simulating the field during training (Lipman et al., 2022; Liu et al., 2022; Albergo et al., 2023). This page
                proves that the regression yields the correct field, shows that <PageLink slug="diffusion">diffusion models</PageLink> are the case of Gaussian paths, and analyzes when the trajectories become straight, so that few integration steps suffice.
            </p>} ko={<p>
                Flow matching은 noise를 데이터로 옮기는 velocity field를 학습한다. Noise와 데이터를 잇는 간단한 경로의 속도를 regression으로 학습하며, 학습 중에 field를 적분하지 않는다(Lipman et al., 2022; Liu et al., 2022; Albergo et al., 2023). 이 페이지에서는 이 regression으로
                올바른 field를 얻음을 증명하고, <PageLink slug="diffusion">diffusion model</PageLink>이 Gaussian 경로를 쓰는 경우에 해당함을 보이며, 적은 step으로 적분할 수 있도록 trajectory가 직선이 되는 조건을 분석한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Given are samples <M x="\boldsymbol{x}_1 \in \mathbb{R}^d"/> of an unknown density <M x="p_1"/> and a noise density <M x="p_0 = \mathcal{N}(\boldsymbol{0}, I)"/>. In this section, time runs from <M x="t = 0"/> (noise) to <M x="t = 1"/> (data), opposite to the page on
                diffusion. We look for a velocity field <M x="\boldsymbol{u}"/> such that the solution of the ordinary differential equation (ODE) has the density <M x="p_1"/> at <M x="t = 1"/>:
            </p>} ko={<p>
                알려지지 않은 density <M x="p_1"/>의 sample <M x="\boldsymbol{x}_1 \in \mathbb{R}^d"/>과 noise의 density <M x="p_0 = \mathcal{N}(\boldsymbol{0}, I)"/>이 주어진다. 이 페이지에서 시각은 <M x="t = 0"/>이 noise이고 <M x="t = 1"/>이 데이터이며, diffusion 페이지와
                방향이 반대이다. 다음 ordinary differential equation(ODE)의 해가 <M x="t = 1"/>에서 density <M x="p_1"/>을 갖게 하는 velocity field <M x="\boldsymbol{u}"/>를 구한다.
            </p>}/>
            <Equation x="\frac{d\boldsymbol{x}}{dt} = \boldsymbol{u}(\boldsymbol{x}, t), \quad \boldsymbol{x}(0) \sim p_0, \qquad \frac{\partial p_t}{\partial t} + \nabla \cdot (p_t\, \boldsymbol{u}) = 0" terms={[
                ["\\boldsymbol{u}(\\boldsymbol{x}, t)", t("new term: velocity field", "새로 추가된 항. velocity field")],
                ["\\boldsymbol{x}(t)", t("trajectory of a point", "한 점의 trajectory")],
                ["p_t", t("density of the points at time t", "시각 t에서 점의 density")],
                ["\\nabla \\cdot", t("divergence with respect to x", "x에 대한 divergence")],
            ]}/>
            <T en={<p>
                The second equation is the continuity equation. It states that the density at a point changes only by the flow of probability <M x="p_t \boldsymbol{u}"/> through its surroundings. Integrated against a smooth test function <M x="\varphi"/>, it reads{" "}
                <M x="\tfrac{d}{dt}\mathbb{E}[\varphi(\boldsymbol{x}(t))] = \mathbb{E}[\nabla\varphi^\top \boldsymbol{u}]"/>, which is the chain rule along a trajectory. Maximum likelihood training of such a model (Chen et al., 2018) solves the ODE in every training step. Flow matching avoids this.
            </p>} ko={<p>
                둘째 식은 continuity equation이다. 한 점의 density는 주위를 지나는 확률의 흐름 <M x="p_t \boldsymbol{u}"/>에 의해서만 변한다는 뜻이다. 매끄러운 test function <M x="\varphi"/>를 곱해 적분하면{" "}
                <M x="\tfrac{d}{dt}\mathbb{E}[\varphi(\boldsymbol{x}(t))] = \mathbb{E}[\nabla\varphi^\top \boldsymbol{u}]"/>가 되며, 이는 trajectory에 chain rule을 적용한 식이다. 이러한 모델을 maximum likelihood로 학습하려면(Chen et al., 2018) 학습 step마다 ODE를
                풀어야 한다. Flow matching에서는 그럴 필요가 없다.
            </p>}/>

            <h2>{t("Marginal Velocity", "Marginal velocity")}</h2>
            <T en={<p>
                Choose a random path between a noise sample and a data sample. A common family scales and adds the two ends with differentiable functions <M x="\alpha"/> and <M x="\sigma"/>:
            </p>} ko={<p>
                Noise sample과 데이터 sample을 잇는 확률적 경로를 정한다. 일반적으로 미분 가능한 함수 <M x="\alpha"/>와 <M x="\sigma"/>를 양 끝점에 곱해 더한다.
            </p>}/>
            <Equation x="\begin{gathered} \boldsymbol{x}_t = \alpha_t\, \boldsymbol{x}_1 + \sigma_t\, \boldsymbol{x}_0, \qquad \dot{\boldsymbol{x}}_t = \dot\alpha_t\, \boldsymbol{x}_1 + \dot\sigma_t\, \boldsymbol{x}_0, \\[2pt] \alpha_0 = 0,\; \sigma_0 = 1, \qquad \alpha_1 = 1,\; \sigma_1 = 0 \end{gathered}" terms={[
                ["\\boldsymbol{x}_0, \\boldsymbol{x}_1", t("noise sample and data sample", "noise sample과 데이터 sample")],
                ["\\boldsymbol{x}_t", t("new term: point on the path at time t", "새로 추가된 항. 시각 t에서 경로 위의 점")],
                ["\\alpha_t, \\sigma_t", t("new term: coefficients of the path; the straight path has α = t and σ = 1 − t", "새로 추가된 항. 경로의 계수. 직선 경로에서는 α = t, σ = 1 − t")],
                ["\\dot{\\boldsymbol{x}}_t", t("velocity of the path", "경로의 속도")],
            ]}/>
            <T en={<p>
                Such paths cross. Two pairs can pass through the same point at the same time with different velocities, while a velocity field has one value there. The mean over all pairs resolves the conflict.
            </p>} ko={<p>
                이러한 경로들은 서로 교차한다. 두 쌍의 경로가 같은 시각에 같은 점을 서로 다른 속도로 지날 수 있지만, velocity field의 값은 하나이다. 모든 쌍에 대한 평균을 쓰면 이 문제가 해결된다.
            </p>}/>
            <Theorem title={t("flow matching generates the data distribution", "flow matching이 데이터 분포를 생성함")}>
                <T en={<p>
                    Let <M x="\boldsymbol{u}(\boldsymbol{x}, t) = \mathbb{E}[\dot{\boldsymbol{x}}_t \mid \boldsymbol{x}_t = \boldsymbol{x}]"/>. If the ODE with this field has unique solutions for <M x="t < 1"/>, then <M x="\boldsymbol{x}(t)"/> has the distribution of{" "}
                    <M x="\boldsymbol{x}_t"/> for all <M x="t < 1"/>. In the limit <M x="t \to 1"/> this is the distribution of the data.
                </p>} ko={<p>
                    <M x="\boldsymbol{u}(\boldsymbol{x}, t) = \mathbb{E}[\dot{\boldsymbol{x}}_t \mid \boldsymbol{x}_t = \boldsymbol{x}]"/>라 하자. 이 field를 갖는 ODE의 해가 <M x="t < 1"/>에서 유일하면, 모든 <M x="t < 1"/>에서 <M x="\boldsymbol{x}(t)"/>는{" "}
                    <M x="\boldsymbol{x}_t"/>와 같은 분포를 갖는다. <M x="t \to 1"/>의 극한은 데이터의 분포이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Let <M x="\varphi"/> be a smooth test function. The chain rule along the random path, followed by conditioning on <M x="\boldsymbol{x}_t"/>, gives
                </p>} ko={<p>
                    <M x="\varphi"/>를 매끄러운 test function이라 하자. 확률적 경로에 chain rule을 적용한 뒤 <M x="\boldsymbol{x}_t"/>로 조건을 주면 다음을 얻는다.
                </p>}/>
                <Equation x="\frac{d}{dt} \mathbb{E}\big[\varphi(\boldsymbol{x}_t)\big] = \mathbb{E}\big[ \nabla \varphi(\boldsymbol{x}_t)^{\top} \dot{\boldsymbol{x}}_t \big] = \mathbb{E}\big[ \nabla \varphi(\boldsymbol{x}_t)^{\top} \boldsymbol{u}(\boldsymbol{x}_t, t) \big]" terms={[
                    ["\\varphi", t("smooth test function", "매끄러운 test function")],
                    ["\\boldsymbol{x}_t, \\dot{\\boldsymbol{x}}_t", t("point on the random path and its velocity", "확률적 경로 위의 점과 그 속도")],
                    ["\\boldsymbol{u}", t("conditional mean of the velocity", "속도의 조건부 평균")],
                ]}/>
                <T en={<p>
                    This is the continuity equation with the field <M x="\boldsymbol{u}"/>, which the solution <M x="\boldsymbol{x}(t)"/> satisfies as well. The distributions agree at <M x="t = 0"/>, where both are <M x="p_0"/>. Under the stated uniqueness they agree for all{" "}
                    <M x="t < 1"/>, and <M x="\boldsymbol{x}_t \to \boldsymbol{x}_1"/> as <M x="t \to 1"/>.
                </p>} ko={<p>
                    이는 field가 <M x="\boldsymbol{u}"/>인 continuity equation이며, ODE의 해 <M x="\boldsymbol{x}(t)"/>도 같은 식을 만족한다. <M x="t = 0"/>에서 두 분포는 모두 <M x="p_0"/>이다. 해가 유일하므로 모든 <M x="t < 1"/>에서 두 분포가 같고, <M x="t \to 1"/>이면{" "}
                    <M x="\boldsymbol{x}_t \to \boldsymbol{x}_1"/>이다.
                </p>}/>
            </Proof>

            <h2>{t("Conditional Flow Matching", "Conditional flow matching")}</h2>
            <T en={<p>
                The conditional mean <M x="\boldsymbol{u}"/> is unknown, so the regression on it cannot be evaluated. The regression on the velocity of a single random path can:
            </p>} ko={<p>
                조건부 평균 <M x="\boldsymbol{u}"/>는 알 수 없으므로 이를 target으로 하는 loss는 계산할 수 없다. 확률적 경로 하나의 속도를 target으로 하는 loss는 계산할 수 있다.
            </p>}/>
            <Equation x="\begin{aligned} \mathcal{L}_{\mathrm{FM}}(\theta) &= \mathbb{E}_{t,\, \boldsymbol{x}_t} \lVert \boldsymbol{v}_\theta(\boldsymbol{x}_t, t) - \boldsymbol{u}(\boldsymbol{x}_t, t) \rVert^2, \\ \mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{t,\, \boldsymbol{x}_0,\, \boldsymbol{x}_1} \lVert \boldsymbol{v}_\theta(\boldsymbol{x}_t, t) - \dot{\boldsymbol{x}}_t \rVert^2 \end{aligned}" terms={[
                ["\\boldsymbol{v}_\\theta", t("new term: network that outputs a velocity", "새로 추가된 항. velocity를 출력하는 network")],
                ["\\mathcal{L}_{\\mathrm{FM}}", t("new term: flow matching objective with the marginal velocity", "새로 추가된 항. marginal velocity를 쓰는 flow matching 목적 함수")],
                ["\\mathcal{L}_{\\mathrm{CFM}}", t("new term: conditional flow matching objective, used for training", "새로 추가된 항. 학습에 쓰는 conditional flow matching 목적 함수")],
                ["\\dot{\\boldsymbol{x}}_t", t("velocity of the sampled path; for the straight path it is x₁ − x₀", "추출한 경로의 속도. 직선 경로에서는 x₁ − x₀")],
                ["\\boldsymbol{u}", t("marginal velocity", "marginal velocity")],
            ]}/>
            <Theorem title={t("equal gradients", "gradient의 일치")}>
                <T en={<p>
                    <M x="\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathcal{L}_{\mathrm{FM}}(\theta) + \mathbb{E}\lVert \dot{\boldsymbol{x}}_t - \boldsymbol{u}(\boldsymbol{x}_t, t) \rVert^2"/>. The last term does not depend on <M x="\theta"/>, so{" "}
                    <M x="\nabla_\theta \mathcal{L}_{\mathrm{CFM}} = \nabla_\theta \mathcal{L}_{\mathrm{FM}}"/> (Lipman et al., 2022).
                </p>} ko={<p>
                    <M x="\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathcal{L}_{\mathrm{FM}}(\theta) + \mathbb{E}\lVert \dot{\boldsymbol{x}}_t - \boldsymbol{u}(\boldsymbol{x}_t, t) \rVert^2"/>이다. 마지막 항은 <M x="\theta"/>에 의존하지 않으므로{" "}
                    <M x="\nabla_\theta \mathcal{L}_{\mathrm{CFM}} = \nabla_\theta \mathcal{L}_{\mathrm{FM}}"/>이다(Lipman et al., 2022).
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Write <M x="\boldsymbol{v}_\theta - \dot{\boldsymbol{x}}_t = (\boldsymbol{v}_\theta - \boldsymbol{u}) + (\boldsymbol{u} - \dot{\boldsymbol{x}}_t)"/> and expand the square. In the cross term, <M x="\boldsymbol{v}_\theta - \boldsymbol{u}"/> is a function of{" "}
                    <M x="(\boldsymbol{x}_t, t)"/>, and the conditional mean of <M x="\boldsymbol{u} - \dot{\boldsymbol{x}}_t"/> given <M x="(\boldsymbol{x}_t, t)"/> is 0.
                </p>} ko={<p>
                    <M x="\boldsymbol{v}_\theta - \dot{\boldsymbol{x}}_t = (\boldsymbol{v}_\theta - \boldsymbol{u}) + (\boldsymbol{u} - \dot{\boldsymbol{x}}_t)"/>로 쓰고 제곱을 전개한다. 교차항에서 <M x="\boldsymbol{v}_\theta - \boldsymbol{u}"/>는{" "}
                    <M x="(\boldsymbol{x}_t, t)"/>의 함수이고, <M x="(\boldsymbol{x}_t, t)"/>가 주어졌을 때 <M x="\boldsymbol{u} - \dot{\boldsymbol{x}}_t"/>의 조건부 평균은 0이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The theorem has the same form as denoising score matching on the page about diffusion. An unknown conditional mean is learned from samples whose individual targets are known, and the training loss does not approach 0.
            </p>} ko={<p>
                이 정리는 diffusion 페이지의 denoising score matching과 형태가 같다. 알 수 없는 조건부 평균을, 각각의 target이 알려진 sample에서 학습한다. 학습 loss는 0에 가까워지지 않는다.
            </p>}/>
            <Example title={t("two modes in one dimension", "1차원의 두 mode")}>
                <T en={<p>
                    Let the data be <M x="1"/> or <M x="-1"/> with probability 1/2 each, for example passing an obstacle on the right or on the left, and use the straight path. Given <M x="x_t = x"/>, Bayes' rule with two Gaussians of mean <M x="\pm t"/> and standard deviation{" "}
                    <M x="1 - t"/> gives <M x="\mathbb{E}[x_1 \mid x] = \tanh(t x/(1 - t)^2)"/>. Since <M x="x_0 = (x - t x_1)/(1 - t)"/>, the velocity is <M x="u(x, t) = \big(\tanh(t x/(1-t)^2) - x\big)/(1-t)"/>. Ten Euler steps of length 0.1 give from two starting values:
                </p>} ko={<p>
                    데이터가 확률 1/2로 <M x="1"/> 또는 <M x="-1"/>이라 하자. 예를 들어 장애물의 오른쪽 또는 왼쪽으로 지나가는 경우이다. 경로는 직선 경로를 쓴다. <M x="x_t = x"/>일 때 평균이 <M x="\pm t"/>, 표준편차가 <M x="1 - t"/>인 두 Gaussian에 Bayes' rule을 적용하면{" "}
                    <M x="\mathbb{E}[x_1 \mid x] = \tanh(t x/(1 - t)^2)"/>이다. <M x="x_0 = (x - t x_1)/(1 - t)"/>이므로 속도는 <M x="u(x, t) = \big(\tanh(t x/(1-t)^2) - x\big)/(1-t)"/>이다. 길이 0.1인 Euler step 열 번을 적용하면 두 시작 값에서 다음을 얻는다.
                </p>}/>
                <table>
                    <thead><tr><th><M x="t"/></th><th>0</th><th>0.2</th><th>0.4</th><th>0.6</th><th>0.8</th><th>0.9</th><th>1</th></tr></thead>
                    <tbody>
                        <tr><th><M x="x"/></th><td>0.300</td><td>0.244</td><td>0.210</td><td>0.251</td><td>0.580</td><td>0.790</td><td>1.000</td></tr>
                        <tr><th><M x="x"/></th><td>−1.200</td><td>−0.975</td><td>−0.834</td><td>−0.838</td><td>−0.918</td><td>−0.959</td><td>−1.000</td></tr>
                    </tbody>
                </table>
                <T en={<p>
                    At <M x="t = 0"/> the velocity is <M x="-x"/> and points to the mean of the data. The decision for one mode is made later. For the exact flow only the start <M x="x(0) = 0"/> leads to the mean 0, by symmetry. The trajectories are curved although every conditional path is a straight line.
                </p>} ko={<p>
                    <M x="t = 0"/>에서 속도는 <M x="-x"/>로 데이터의 평균을 향한다. 어느 mode로 갈지는 그 뒤에 정해진다. 정확한 flow에서는 대칭성에 의해 <M x="x(0) = 0"/>에서 시작할 때만 평균 0에 도달한다. 조건부 경로는 모두 직선이지만 trajectory는 곡선이다.
                </p>}/>
            </Example>

            <h2>{t("Gaussian Paths and Diffusion", "Gaussian 경로와 diffusion")}</h2>
            <T en={<p>
                With Gaussian noise that is independent of the data, the path is the marginal of a diffusion process. The variance-preserving process has <M x="\alpha_t = \sqrt{\bar\alpha(1 - t)}"/> and <M x="\sigma_t = \sqrt{1 - \bar\alpha(1 - t)}"/>. Let{" "}
                <M x="\boldsymbol{\epsilon}^*(\boldsymbol{x}, t) = \mathbb{E}[\boldsymbol{x}_0 \mid \boldsymbol{x}_t = \boldsymbol{x}]"/> be the optimal noise prediction. Eliminating <M x="\boldsymbol{x}_1 = (\boldsymbol{x}_t - \sigma_t \boldsymbol{x}_0)/\alpha_t"/> from the
                velocity gives
            </p>} ko={<p>
                Noise가 데이터와 독립인 Gaussian이면 이 경로는 diffusion process의 주변분포이다. Variance-preserving process에서는 <M x="\alpha_t = \sqrt{\bar\alpha(1 - t)}"/>, <M x="\sigma_t = \sqrt{1 - \bar\alpha(1 - t)}"/>이다. 최적의 noise 예측을{" "}
                <M x="\boldsymbol{\epsilon}^*(\boldsymbol{x}, t) = \mathbb{E}[\boldsymbol{x}_0 \mid \boldsymbol{x}_t = \boldsymbol{x}]"/>라 하자. 속도에서 <M x="\boldsymbol{x}_1 = (\boldsymbol{x}_t - \sigma_t \boldsymbol{x}_0)/\alpha_t"/>을 소거하면 다음을 얻는다.
            </p>}/>
            <Equation x="\boldsymbol{u}(\boldsymbol{x}, t) = \frac{\dot\alpha_t}{\alpha_t}\, \boldsymbol{x} + \Big( \dot\sigma_t - \frac{\dot\alpha_t \sigma_t}{\alpha_t} \Big)\, \boldsymbol{\epsilon}^*(\boldsymbol{x}, t), \qquad \boldsymbol{\epsilon}^* = -\sigma_t\, \nabla \log p_t(\boldsymbol{x})" terms={[
                ["\\boldsymbol{\\epsilon}^*", t("optimal noise prediction", "최적의 noise 예측")],
                ["\\nabla \\log p_t", t("score of the density at time t", "시각 t에서 density의 score")],
                ["\\alpha_t, \\sigma_t", t("coefficients of the path; a dot denotes the derivative in t", "경로의 계수. 점은 t에 대한 미분을 나타낸다")],
                ["\\boldsymbol{u}", t("marginal velocity", "marginal velocity")],
            ]}/>
            <T en={<p>
                Velocity, noise and score are thus linear functions of each other with known coefficients, and a network for one of them yields the others. A velocity network and the noise prediction that corresponds to it satisfy{" "}
                <M x="\lVert \boldsymbol{v}_\theta - \boldsymbol{u} \rVert^2 = (\dot\sigma_t - \dot\alpha_t \sigma_t/\alpha_t)^2\, \lVert \boldsymbol{\epsilon}_\theta - \boldsymbol{\epsilon}^* \rVert^2"/>. The two objectives differ only in the weight of the noise levels. For the straight path the factor is{" "}
                <M x="1/t^2"/>, so flow matching emphasizes the times near the noise. The choice of <M x="(\alpha, \sigma)"/> also changes the ODE, but in a limited way.
            </p>} ko={<p>
                즉 velocity, noise, score는 서로 계수가 알려진 선형 함수이며, 그중 하나를 출력하는 network에서 나머지를 구할 수 있다. Velocity network와 이에 대응하는 noise 예측은{" "}
                <M x="\lVert \boldsymbol{v}_\theta - \boldsymbol{u} \rVert^2 = (\dot\sigma_t - \dot\alpha_t \sigma_t/\alpha_t)^2\, \lVert \boldsymbol{\epsilon}_\theta - \boldsymbol{\epsilon}^* \rVert^2"/>을 만족한다. 두 목적 함수는 noise 단계의 weight만 다르다. 직선 경로에서
                이 계수는 <M x="1/t^2"/>이므로 flow matching은 noise에 가까운 시각을 강조한다. <M x="(\alpha, \sigma)"/>의 선택은 ODE도 바꾸지만 그 범위는 다음과 같이 제한된다.
            </p>}/>
            <Theorem title={t("Gaussian paths have the same trajectories up to scale and time", "Gaussian 경로의 trajectory는 scale과 시간을 제외하고 같음")}>
                <T en={<p>
                    Let <M x="r = \sigma_t/\alpha_t"/> and <M x="\bar{\boldsymbol{x}} = \boldsymbol{x}/\alpha_t"/>. For every choice of <M x="(\alpha, \sigma)"/> with decreasing <M x="r"/>, the ODE takes the same form,
                </p>} ko={<p>
                    <M x="r = \sigma_t/\alpha_t"/>, <M x="\bar{\boldsymbol{x}} = \boldsymbol{x}/\alpha_t"/>라 하자. <M x="r"/>이 감소하는 모든 <M x="(\alpha, \sigma)"/>에 대해 ODE는 같은 형태가 된다.
                </p>}/>
                <Equation x="\frac{d\bar{\boldsymbol{x}}}{dr} = \mathbb{E}\big[ \boldsymbol{x}_0 \mid \boldsymbol{x}_1 + r\, \boldsymbol{x}_0 = \bar{\boldsymbol{x}} \big]" terms={[
                    ["r", t("new term: noise-to-signal ratio σ/α, used as the time variable", "새로 추가된 항. 시간 변수로 쓰는 noise와 signal의 비 σ/α")],
                    ["\\bar{\\boldsymbol{x}}", t("rescaled state x/α", "scale을 조정한 상태 x/α")],
                    ["\\boldsymbol{x}_0, \\boldsymbol{x}_1", t("noise and data", "noise와 데이터")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    By the quotient rule and the formula for <M x="\boldsymbol{u}"/>, <M x="d\bar{\boldsymbol{x}}/dt = \boldsymbol{u}/\alpha - \dot\alpha \boldsymbol{x}/\alpha^2 = (\dot\sigma/\alpha - \dot\alpha\sigma/\alpha^2)\, \boldsymbol{\epsilon}^* = \dot r\, \boldsymbol{\epsilon}^*"/>. The event{" "}
                    <M x="\boldsymbol{x}_t = \boldsymbol{x}"/> is <M x="\boldsymbol{x}_1 + r\boldsymbol{x}_0 = \bar{\boldsymbol{x}}"/>, so <M x="\boldsymbol{\epsilon}^*"/> depends only on <M x="\bar{\boldsymbol{x}}"/> and <M x="r"/>.
                </p>} ko={<p>
                    몫의 미분법과 <M x="\boldsymbol{u}"/>의 식에서 <M x="d\bar{\boldsymbol{x}}/dt = \boldsymbol{u}/\alpha - \dot\alpha \boldsymbol{x}/\alpha^2 = (\dot\sigma/\alpha - \dot\alpha\sigma/\alpha^2)\, \boldsymbol{\epsilon}^* = \dot r\, \boldsymbol{\epsilon}^*"/>이다. 사건{" "}
                    <M x="\boldsymbol{x}_t = \boldsymbol{x}"/>는 <M x="\boldsymbol{x}_1 + r\boldsymbol{x}_0 = \bar{\boldsymbol{x}}"/>와 같으므로 <M x="\boldsymbol{\epsilon}^*"/>는 <M x="\bar{\boldsymbol{x}}"/>와 <M x="r"/>에만 의존한다.
                </p>}/>
            </Proof>
            <T en={<p>
                With exact integration, the diffusion path and the straight path map a noise vector to the same data point. They differ in the error of a numerical integration. An Euler step of length <M x="h"/> on the straight path has a simple form, because <M x="\boldsymbol{x} = t\hat{\boldsymbol{x}}_1 + (1-t)\boldsymbol{\epsilon}^*"/> and{" "}
                <M x="\boldsymbol{u} = \hat{\boldsymbol{x}}_1 - \boldsymbol{\epsilon}^*"/> with <M x="\hat{\boldsymbol{x}}_1 = \mathbb{E}[\boldsymbol{x}_1 \mid \boldsymbol{x}_t = \boldsymbol{x}]"/>:
            </p>} ko={<p>
                정확히 적분하면 diffusion 경로와 직선 경로는 noise 벡터 하나를 같은 데이터로 옮긴다. 두 경로는 수치 적분의 오차가 다르다. <M x="\hat{\boldsymbol{x}}_1 = \mathbb{E}[\boldsymbol{x}_1 \mid \boldsymbol{x}_t = \boldsymbol{x}]"/>이라 하면{" "}
                <M x="\boldsymbol{x} = t\hat{\boldsymbol{x}}_1 + (1-t)\boldsymbol{\epsilon}^*"/>, <M x="\boldsymbol{u} = \hat{\boldsymbol{x}}_1 - \boldsymbol{\epsilon}^*"/>이므로, 직선 경로에서 길이 <M x="h"/>인 Euler step은 다음과 같다.
            </p>}/>
            <Equation x="\boldsymbol{x} + h\, \boldsymbol{u}(\boldsymbol{x}, t) = (t + h)\, \hat{\boldsymbol{x}}_1 + (1 - t - h)\, \boldsymbol{\epsilon}^*" terms={[
                ["h", t("length of the step", "step의 길이")],
                ["\\hat{\\boldsymbol{x}}_1", t("estimate of the data point", "데이터의 추정값")],
                ["\\boldsymbol{\\epsilon}^*", t("estimate of the noise", "noise의 추정값")],
            ]}/>
            <T en={<p>
                This is the DDIM step with <M x="\alpha = t"/> and <M x="\sigma = 1 - t"/>. Euler integration of flow matching on the straight path and DDIM on the same path are the same algorithm.
            </p>} ko={<p>
                이는 <M x="\alpha = t"/>, <M x="\sigma = 1 - t"/>일 때의 DDIM step이다. 즉 직선 경로에서 flow matching의 Euler 적분과 DDIM은 같은 알고리즘이다.
            </p>}/>

            <h2>Rectified Flow</h2>
            <T en={<p>
                So far noise and data were paired independently. The theorem on the marginal velocity holds for every joint distribution, or coupling, of <M x="(\boldsymbol{x}_0, \boldsymbol{x}_1)"/> with the given marginals. Liu et al. (2022) use this freedom. Rectification integrates the learned flow from{" "}
                <M x="\boldsymbol{z}_0 = \boldsymbol{x}_0"/> to <M x="\boldsymbol{z}_1"/> and trains a second flow on the pairs <M x="(\boldsymbol{z}_0, \boldsymbol{z}_1)"/>. All paths in this section are straight, <M x="\boldsymbol{x}_t = t\boldsymbol{x}_1 + (1 - t)\boldsymbol{x}_0"/>.
            </p>} ko={<p>
                지금까지는 noise와 데이터를 독립적으로 짝지었다. Marginal velocity에 대한 정리는 주어진 주변분포를 갖는 <M x="(\boldsymbol{x}_0, \boldsymbol{x}_1)"/>의 모든 결합분포, 즉 coupling에 대해 성립한다. Liu et al.(2022)은 이 점을 이용한다. Rectification은 학습한 flow를{" "}
                <M x="\boldsymbol{z}_0 = \boldsymbol{x}_0"/>에서 <M x="\boldsymbol{z}_1"/>로 적분하고, 쌍 <M x="(\boldsymbol{z}_0, \boldsymbol{z}_1)"/>로 둘째 flow를 학습한다. 이 절에서 경로는 모두 직선 <M x="\boldsymbol{x}_t = t\boldsymbol{x}_1 + (1 - t)\boldsymbol{x}_0"/>이다.
            </p>}/>
            <Theorem title={t("transport cost and straightness", "transport cost와 straightness")}>
                <T en={<p>
                    Let <M x="\boldsymbol{z}_t"/> be the exact flow for the coupling <M x="(\boldsymbol{x}_0, \boldsymbol{x}_1)"/>. For every convex function <M x="c"/>, <M x="\mathbb{E}\,c(\boldsymbol{z}_1 - \boldsymbol{z}_0) \le \mathbb{E}\,c(\boldsymbol{x}_1 - \boldsymbol{x}_0)"/>. For
                    the squared distance the decrease is
                </p>} ko={<p>
                    <M x="\boldsymbol{z}_t"/>가 coupling <M x="(\boldsymbol{x}_0, \boldsymbol{x}_1)"/>에 대한 정확한 flow라 하자. 모든 convex 함수 <M x="c"/>에 대해 <M x="\mathbb{E}\,c(\boldsymbol{z}_1 - \boldsymbol{z}_0) \le \mathbb{E}\,c(\boldsymbol{x}_1 - \boldsymbol{x}_0)"/>이다. 거리의
                    제곱에서 감소량은 다음과 같다.
                </p>}/>
                <Equation x="\begin{gathered} \mathbb{E}\lVert \boldsymbol{x}_1 - \boldsymbol{x}_0 \rVert^2 - \mathbb{E}\lVert \boldsymbol{z}_1 - \boldsymbol{z}_0 \rVert^2 = S(\boldsymbol{z}) + V, \\[4pt] S(\boldsymbol{z}) = \int_0^1 \mathbb{E}\, \lVert (\boldsymbol{z}_1 - \boldsymbol{z}_0) - \dot{\boldsymbol{z}}_t \rVert^2\, dt, \qquad V = \int_0^1 \mathbb{E}\, \lVert (\boldsymbol{x}_1 - \boldsymbol{x}_0) - \boldsymbol{u}(\boldsymbol{x}_t, t) \rVert^2\, dt \end{gathered}" terms={[
                    ["S(\\boldsymbol{z})", t("new term: straightness of the flow; 0 if every trajectory is a straight line with constant speed", "새로 추가된 항. flow의 straightness. 모든 trajectory가 속도가 일정한 직선이면 0")],
                    ["V", t("new term: variance of the velocities of the paths that meet in a point; 0 if the straight paths do not cross", "새로 추가된 항. 한 점에서 만나는 경로들의 속도의 분산. 직선 경로가 교차하지 않으면 0")],
                    ["\\boldsymbol{z}_t", t("trajectory of the flow", "flow의 trajectory")],
                    ["\\boldsymbol{x}_t", t("point on the straight path of a pair", "한 쌍을 잇는 직선 경로 위의 점")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Since <M x="\boldsymbol{z}_1 - \boldsymbol{z}_0 = \int_0^1 \boldsymbol{u}(\boldsymbol{z}_t, t)\, dt"/>, Jensen's inequality over <M x="t"/> gives <M x="\mathbb{E}\,c(\boldsymbol{z}_1 - \boldsymbol{z}_0) \le \int_0^1 \mathbb{E}\,c(\boldsymbol{u}(\boldsymbol{z}_t, t))\, dt"/>. By the
                    theorem on the marginal velocity, <M x="\boldsymbol{z}_t"/> can be replaced by <M x="\boldsymbol{x}_t"/>. Jensen's inequality for <M x="\boldsymbol{u}(\boldsymbol{x}_t, t) = \mathbb{E}[\boldsymbol{x}_1 - \boldsymbol{x}_0 \mid \boldsymbol{x}_t]"/> bounds the integrand by{" "}
                    <M x="\mathbb{E}\,c(\boldsymbol{x}_1 - \boldsymbol{x}_0)"/>.
                </p>} ko={<p>
                    <M x="\boldsymbol{z}_1 - \boldsymbol{z}_0 = \int_0^1 \boldsymbol{u}(\boldsymbol{z}_t, t)\, dt"/>이므로 <M x="t"/>에 대한 Jensen's inequality에서 <M x="\mathbb{E}\,c(\boldsymbol{z}_1 - \boldsymbol{z}_0) \le \int_0^1 \mathbb{E}\,c(\boldsymbol{u}(\boldsymbol{z}_t, t))\, dt"/>를
                    얻는다. Marginal velocity에 대한 정리에 의해 <M x="\boldsymbol{z}_t"/>를 <M x="\boldsymbol{x}_t"/>로 바꿀 수 있다. <M x="\boldsymbol{u}(\boldsymbol{x}_t, t) = \mathbb{E}[\boldsymbol{x}_1 - \boldsymbol{x}_0 \mid \boldsymbol{x}_t]"/>에 다시 Jensen's inequality를
                    적용하면 피적분 함수는 <M x="\mathbb{E}\,c(\boldsymbol{x}_1 - \boldsymbol{x}_0)"/>을 넘지 않는다.
                </p>}/>
                <T en={<p>
                    For the squared norm both steps have an exact remainder. The variance decomposition over <M x="t"/> gives <M x="\int_0^1 \mathbb{E}\lVert \dot{\boldsymbol{z}}_t \rVert^2 dt = \mathbb{E}\lVert \boldsymbol{z}_1 - \boldsymbol{z}_0 \rVert^2 + S(\boldsymbol{z})"/>, because{" "}
                    <M x="\boldsymbol{z}_1 - \boldsymbol{z}_0"/> is the mean of <M x="\dot{\boldsymbol{z}}_t"/> over the time. The decomposition given <M x="\boldsymbol{x}_t"/> gives{" "}
                    <M x="\mathbb{E}\lVert \boldsymbol{x}_1 - \boldsymbol{x}_0 \rVert^2 = \int_0^1 \mathbb{E}\lVert \boldsymbol{u}(\boldsymbol{x}_t, t) \rVert^2 dt + V"/>. The two integrals are equal.
                </p>} ko={<p>
                    제곱 norm에서는 두 부등식의 차이를 정확히 구할 수 있다. <M x="\boldsymbol{z}_1 - \boldsymbol{z}_0"/>은 시간에 대한 <M x="\dot{\boldsymbol{z}}_t"/>의 평균이므로, <M x="t"/>에 대한 분산 분해에서{" "}
                    <M x="\int_0^1 \mathbb{E}\lVert \dot{\boldsymbol{z}}_t \rVert^2 dt = \mathbb{E}\lVert \boldsymbol{z}_1 - \boldsymbol{z}_0 \rVert^2 + S(\boldsymbol{z})"/>를 얻는다. <M x="\boldsymbol{x}_t"/>를 조건으로 한 분해에서는{" "}
                    <M x="\mathbb{E}\lVert \boldsymbol{x}_1 - \boldsymbol{x}_0 \rVert^2 = \int_0^1 \mathbb{E}\lVert \boldsymbol{u}(\boldsymbol{x}_t, t) \rVert^2 dt + V"/>를 얻는다. 두 적분은 같다.
                </p>}/>
            </Proof>
            <T en={<p>
                Summing the identity over <M x="K"/> repetitions, the costs telescope and <M x="\sum_{k=1}^{K} S(\boldsymbol{z}^{(k)}) \le \mathbb{E}\lVert \boldsymbol{x}_1 - \boldsymbol{x}_0 \rVert^2"/>. The smallest straightness among them is therefore at most of order <M x="1/K"/>. A flow with{" "}
                <M x="S = 0"/> is integrated exactly by a single Euler step. In one dimension, one rectification is enough. Trajectories of an ODE on the line cannot cross, so <M x="z_1"/> is an increasing function of <M x="z_0"/>. The straight lines between such pairs do not cross
                either, hence <M x="V = 0"/> for the new coupling, and the second flow follows these lines. In several dimensions this holds only in the limit. The end points then need not minimize the transport cost, so rectification is not a method for optimal transport.
            </p>} ko={<p>
                이 등식을 <M x="K"/>번의 rectification에 대해 더하면 중간의 cost가 상쇄되어 <M x="\sum_{k=1}^{K} S(\boldsymbol{z}^{(k)}) \le \mathbb{E}\lVert \boldsymbol{x}_1 - \boldsymbol{x}_0 \rVert^2"/>을 얻는다. 따라서 이들 가운데 가장 작은 straightness는 <M x="1/K"/>의 차수를
                넘지 않는다. <M x="S = 0"/>인 flow는 Euler step 한 번으로 정확히 적분된다. 1차원에서는 rectification 한 번으로 충분하다. 직선 위에서 ODE의 trajectory는 교차할 수 없으므로 <M x="z_1"/>은 <M x="z_0"/>의 증가함수이다. 이러한 쌍을 잇는 직선도 교차하지 않으므로 새로운
                coupling에서 <M x="V = 0"/>이고, 둘째 flow는 이 직선을 따른다. 여러 차원에서는 극한에서만 성립한다. 그때에도 끝점이 transport cost를 최소화한다는 보장은 없으므로 rectification은 optimal transport를 푸는 방법이 아니다.
            </p>}/>
            <T en={<p>
                A different way to reduce crossings is to choose the pairs before training. Tong et al. (2023) compute the optimal assignment between the noise vectors and the examples of each batch, and train on the assigned pairs. The cost is one assignment problem per batch, and the bias of the batchwise
                assignment decreases with the batch size.
            </p>} ko={<p>
                교차를 줄이는 다른 방법은 학습하기 전에 쌍을 정하는 것이다. Tong et al.(2023)은 batch마다 noise 벡터와 example 사이의 최적 assignment를 구하고 그 쌍으로 학습한다. Batch마다 assignment 문제를 하나 풀어야 하며, batch 단위로 구하는 데서 생기는 bias는 batch size가 커지면
                감소한다.
            </p>}/>

            <Algorithm code={`def train_step(x1, θ):
    x0 ~ N(0, I)
    t ~ uniform(0, 1)
    x ← t · x1 + (1 - t) · x0
    return adam(θ, ∇ mean((v_θ(x, t) - (x1 - x0))²))    # 1

def sample(θ, N):
    x ~ N(0, I)
    for n in 0 … N - 1:
        x ← x + v_θ(x, n / N) / N                       # 2
    return x

def rectify(θ, M):
    pairs ← []
    for i in 1 … M:
        z0 ~ N(0, I)
        pairs.append((z0, integrate(v_θ, z0)))          # 3
    return train(pairs)                                 # 4`} steps={[
                {en: <>The target is the difference of the two samples. A step costs one forward and one backward pass, and no ODE is solved.</>,
                    ko: <>Target은 두 sample의 차이다. Step 하나의 비용은 forward pass와 backward pass 한 번씩이며 ODE를 풀지 않는다.</>},
                {en: <>The last evaluation is at <M x="t = 1 - 1/N"/>. The exact velocity <M x="(\hat{\boldsymbol{x}}_1 - \boldsymbol{x})/(1 - t)"/> is undefined at <M x="t = 1"/> and is not needed there.</>,
                    ko: <>마지막 계산은 <M x="t = 1 - 1/N"/>에서 한다. 정확한 속도 <M x="(\hat{\boldsymbol{x}}_1 - \boldsymbol{x})/(1 - t)"/>는 <M x="t = 1"/>에서 정의되지 않으며, 그 값은 필요하지 않다.</>},
                {en: <>The pairs require an accurate integration. Errors of <M x="\boldsymbol{z}_1"/> become errors of the data distribution of the second flow.</>,
                    ko: <>쌍을 만들 때는 정확히 적분해야 한다. <M x="\boldsymbol{z}_1"/>의 오차는 둘째 flow가 학습하는 데이터 분포의 오차가 된다.</>},
                {en: <>Training uses the fixed pairs instead of new noise. This is the same regression as in <code>train_step</code>.</>,
                    ko: <>학습할 때 noise를 새로 추출하지 않고 이 쌍을 그대로 쓴다. Regression은 <code>train_step</code>과 같다.</>},
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                The data are the mixtures of grasp positions from the page on diffusion. The marginal velocities of the diffusion path and of the straight path are evaluated in closed form, so their error is only due to the Euler steps. The third field is the second rectified flow. Its network has two hidden layers of 64
                tanh units and was trained for 8,000 steps with batch size 256 on 8,192 pairs, which were computed with 200 Euler steps of the straight path.
            </p>} ko={<p>
                데이터는 diffusion 페이지에서 쓴 grasp 위치의 mixture이다. Diffusion 경로와 직선 경로의 marginal velocity는 닫힌 형태로 계산하므로, 오차는 Euler step에서만 생긴다. 셋째 field는 둘째 rectified flow이다. 이 network는 tanh unit 64개로 된 hidden layer 두 개를 가지며, 직선 경로를
                Euler step 200번으로 적분하여 만든 쌍 8,192개로 batch size 256, 8,000 step 동안 학습했다.
            </p>}/>
            <FlowLab/>
            <table>
                <caption>{t("Table 1. Straightness S and mean squared distance between the two ends of 1,000 trajectories, integrated with 500 Euler steps. With independent pairs, the mean squared distance is 3.60, 3.35 and 3.59", "표 1. Trajectory 1,000개의 straightness S와 양 끝점 사이 거리의 제곱 평균. Euler step 500번으로 적분했다. 독립적으로 짝지으면 거리의 제곱 평균은 3.60, 3.35, 3.59이다")}</caption>
                <thead>
                    <tr><th rowSpan={2}/><th colSpan={2}>{t("rim of a bowl", "그릇의 테두리")}</th><th colSpan={2}>{t("two handles", "두 손잡이")}</th><th colSpan={2}>{t("three objects", "물체 세 개")}</th></tr>
                    <tr>{["a", "b", "c"].flatMap((k) => [<th key={`${k}1`}><M x="S"/></th>, <th key={`${k}2`}>{t("cost", "cost")}</th>])}</tr>
                </thead>
                <tbody>
                    {[[t("diffusion path", "diffusion 경로"), "1.264", "0.359", "2.029", "1.126", "1.613", "0.742"], [t("straight path", "직선 경로"), "0.964", "0.358", "0.704", "1.124", "0.878", "0.743"], [t("rectified", "rectified"), "0.003", "0.352", "0.001", "1.123", "0.002", "0.737"],
                    ].map(([k, ...v]) => <tr key={k}><th>{k}</th>{v.map((x, i) => <td key={i}>{x}</td>)}</tr>)}
                </tbody>
            </table>
            <T en={<p>
                The diffusion path and the straight path have the same cost up to the integration error, since their exact end points agree. The straight path is straighter, but far from straight. After one rectification, the straightness is below 0.4% of its value for the first flow.
            </p>} ko={<p>
                Diffusion 경로와 직선 경로는 정확한 끝점이 같으므로 적분 오차를 제외하면 cost가 같다. 직선 경로의 trajectory가 더 곧지만 직선과는 차이가 크다. Rectification을 한 번 적용하면 straightness는 첫째 flow의 0.4%보다 작아진다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Two handles: root mean square distance of 1,000 end points from those of the exact flow, and in parentheses the energy distance to 1,000 data samples. Two independent sets of data samples have the energy distance 0.015", "표 2. 두 손잡이. 끝점 1,000개와 정확한 flow의 끝점 사이의 평균제곱근 거리와, 괄호 안에 데이터 sample 1,000개와의 energy distance. 독립적으로 추출한 두 데이터 sample 사이의 energy distance는 0.015이다")}</caption>
                <thead><tr><th>{t("Euler steps", "Euler step 수")}</th><th>{t("diffusion path", "diffusion 경로")}</th><th>{t("straight path", "직선 경로")}</th><th>rectified</th></tr></thead>
                <tbody>
                    {[["1", "1.059 (0.271)", "1.207 (1.107)", "0.110 (0.004)"], ["2", "0.891 (0.221)", "0.544 (0.210)", "0.080 (0.003)"], ["4", "0.433 (0.072)", "0.165 (0.020)", "0.071 (0.003)"], ["8", "0.154 (0.010)", "0.070 (0.009)", "0.069 (0.003)"],
                        ["16", "0.061 (0.005)", "0.037 (0.005)", "0.069 (0.003)"], ["32", "0.028 (0.004)", "0.019 (0.003)", "0.069 (0.002)"], ["64", "0.014 (0.003)", "0.009 (0.003)", "0.070 (0.002)"],
                    ].map(([k, ...v]) => <tr key={k}><th>{k}</th>{v.map((x, i) => <td key={i}>{x}</td>)}</tr>)}
                </tbody>
            </table>
            <T en={<p>
                With one step on the straight path, every point moves to the mean of the data between the two handles, because <M x="\boldsymbol{u}(\boldsymbol{x}, 0) = \mathbb{E}[\boldsymbol{x}_1] - \boldsymbol{x}"/>. With one step on the diffusion path the points hardly move, since the velocity is almost
                0 near the noise. Its smaller energy distance is therefore not a sign of better samples. With four to eight steps the straight path has less than half of the error of the diffusion path. The rectified flow needs a single step. Its error does not fall below 0.07,
                which is an error of the network and not of the integration. With 16 steps it is caused by 2 of the 1,000 points, which start near the boundary between the two regions and are moved to the other handle. The error of the remaining points is 0.013.
            </p>} ko={<p>
                <M x="\boldsymbol{u}(\boldsymbol{x}, 0) = \mathbb{E}[\boldsymbol{x}_1] - \boldsymbol{x}"/>이므로, 직선 경로를 한 step으로 적분하면 모든 점이 두 손잡이 사이에 있는 데이터의 평균으로 이동한다. Diffusion 경로에서는 noise 근처의 속도가 거의 0이어서 한 step으로는 점이 거의 움직이지 않는다. 따라서
                energy distance가 더 작다고 해서 sample이 더 좋은 것은 아니다. 4 step과 8 step에서 직선 경로의 오차는 diffusion 경로의 절반보다 작다. Rectified flow는 한 step이면 된다. 이 flow의 오차는 0.07보다 작아지지 않는데, 이는 적분이 아니라 network의 오차이다. 16 step에서 이 오차는
                1,000개 가운데 2개의 점에서 생긴다. 이 점들은 두 영역의 경계 근처에서 시작하여 다른 쪽 손잡이로 이동한다. 나머지 점의 오차는 0.013이다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Straight conditional paths.</strong> The straight line between noise and data does not make the trajectories of the flow straight. With independent pairs, <M x="S"/> remains large, and one Euler step returns the mean of the data.</li>
                <li><strong>Error of rectification.</strong> The second flow is trained on generated samples and inherits their errors. Each repetition adds an approximation error, so in practice one rectification is common, often followed by distillation (Liu et al., 2022).</li>
                <li><strong>Modes that are far apart.</strong> A continuous flow maps connected sets to connected sets. Between separate modes, the velocity changes rapidly near the boundary of the regions that lead to each mode. A smooth network places some points between the modes.</li>
                <li><strong>Weight of the times.</strong> The uniform distribution of <M x="t"/> is a choice, as is the straight path. Other distributions change the weights of the regression and can improve a finite network (Lipman et al., 2024).</li>
                <li><strong>Data on a lower-dimensional set.</strong> If <M x="p_1"/> is concentrated on points or a surface, the exact velocity is unbounded for <M x="t \to 1"/>, and the step length near the end must be chosen with care.</li>
            </ul>} ko={<ul>
                <li><strong>직선인 조건부 경로.</strong> Noise와 데이터를 직선으로 이어도 flow의 trajectory가 직선이 되지는 않는다. 독립적으로 짝지으면 <M x="S"/>가 크고, Euler step 한 번의 결과는 데이터의 평균이다.</li>
                <li><strong>Rectification의 오차.</strong> 둘째 flow는 생성한 sample로 학습하므로 그 오차를 이어받는다. 반복할 때마다 근사 오차가 더해지므로 실제로는 한 번만 적용하고 distillation을 이어서 쓰는 경우가 많다(Liu et al., 2022).</li>
                <li><strong>멀리 떨어진 mode.</strong> 연속인 flow는 연결된 집합을 연결된 집합으로 옮긴다. 떨어진 mode 사이에서는 각 mode로 이어지는 영역의 경계 근처에서 속도가 급격히 변한다. 매끄러운 network는 일부 점을 mode 사이에 놓는다.</li>
                <li><strong>시각의 weight.</strong> <M x="t"/>의 균등분포는 직선 경로와 마찬가지로 하나의 선택이다. 다른 분포를 쓰면 regression의 weight가 바뀌며, 유한한 network의 결과가 좋아질 수 있다(Lipman et al., 2024).</li>
                <li><strong>낮은 차원의 집합에 있는 데이터.</strong> <M x="p_1"/>이 점이나 곡면에 집중되어 있으면 <M x="t \to 1"/>에서 정확한 속도가 유계가 아니므로 끝부분의 step 길이를 주의하여 정해야 한다.</li>
            </ul>}/>
            <T en={<p>
                Robot policies apply the method to action sequences with the observation as a condition. The page on <PageLink slug="vla">vision-language-action models</PageLink> gives the objective and the results for this case.
            </p>} ko={<p>
                로봇 policy에서는 observation을 조건으로 하여 이 방법을 action sequence에 적용한다. 이 경우의 목적 함수와 결과는 <PageLink slug="vla">vision-language-action model</PageLink> 페이지에서 다룬다.
            </p>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/generative/flow.py", code: python}, {path: "python/ai/generative/planar.py", code: planar}, {path: "document/src/engine/flow.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud, <a href="https://arxiv.org/abs/1806.07366">Neural Ordinary Differential Equations</a>, NeurIPS, 2018.</li>
                <li>Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le, <a href="https://arxiv.org/abs/2210.02747">Flow Matching for Generative Modeling</a>, 2022.</li>
                <li>X. Liu, C. Gong, Q. Liu, <a href="https://arxiv.org/abs/2209.03003">Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow</a>, 2022.</li>
                <li>M. S. Albergo, N. M. Boffi, E. Vanden-Eijnden, <a href="https://arxiv.org/abs/2303.08797">Stochastic Interpolants: A Unifying Framework for Flows and Diffusions</a>, 2023.</li>
                <li>A. Tong, K. Fatras, N. Malkin, G. Huguet, Y. Zhang, J. Rector-Brooks, et al., <a href="https://arxiv.org/abs/2302.00482">Improving and generalizing flow-based generative models with minibatch optimal transport</a>, 2023.</li>
                <li>Y. Lipman, M. Havasi, P. Holderrieth, N. Shaul, M. Le, B. Karrer, et al., <a href="https://arxiv.org/abs/2412.06264">Flow Matching Guide and Code</a>, 2024.</li>
            </ul>
        </>
    )
}

export default FlowMatching
