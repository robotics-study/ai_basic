import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import DiffusionLab from "../views/DiffusionLab"
import python from "../../../python/ai/generative/diffusion.py?raw"
import network from "../../../python/ai/generative/unet.py?raw"
import training from "../../../python/ai/generative/train_unet.py?raw"
import typescript from "../engine/diffusion.ts?raw"

const RL = "https://robotics-study.github.io/reinforce_learning_basic/algo/diffusion_policy"

const Diffusion = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A diffusion model generates data by reversing a process that adds noise. The forward process turns every data point gradually into Gaussian noise and has no parameters. A network learns to predict the added noise, and this prediction determines the reverse
                process (Sohl-Dickstein et al., 2015; Ho et al., 2020). This page derives the training objective from the bound of the <PageLink slug="vae">variational autoencoder</PageLink>, shows that the noise prediction is a scaled score, and proves that a
                stochastic and a deterministic reverse process generate the same distribution.
            </p>} ko={<p>
                Diffusion model은 noise를 더하는 과정을 거꾸로 진행하여 데이터를 생성한다. Forward process는 모든 데이터를 점차 Gaussian noise로 바꾸며 파라미터가 없다. Network는 더해진 noise를 예측하도록 학습하고, 이 예측이 reverse process를
                정한다(Sohl-Dickstein et al., 2015; Ho et al., 2020). 이 페이지에서는 <PageLink slug="vae">variational autoencoder</PageLink>의 bound에서 학습 목적 함수를 유도하고, noise의 예측이 score에 시각마다 정해진 계수를 곱한 것임을 보이며, stochastic한 reverse process와
                deterministic한 reverse process가 같은 분포를 생성함을 증명한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Given are independent samples <M x="\boldsymbol{x}_0 \in \mathbb{R}^d"/> of an unknown density <M x="q_0"/>. The task is to construct a procedure that draws new samples of <M x="q_0"/>, optionally for a given condition <M x="c"/> such as a class. The density
                itself is not required. A VAE solves the task in one step from <M x="\boldsymbol{z}"/> to <M x="\boldsymbol{x}"/> and must learn the encoder. A diffusion model fixes the encoder and divides the map into many steps, each of which is nearly
                Gaussian.
            </p>} ko={<p>
                알려지지 않은 density <M x="q_0"/>의 독립인 sample <M x="\boldsymbol{x}_0 \in \mathbb{R}^d"/>이 주어진다. 목표는 <M x="q_0"/>의 새로운 sample을 추출하는 절차를 만드는 것이다. Class와 같은 조건 <M x="c"/>가 주어질 수도 있다. Density 자체를
                구할 필요는 없다. VAE는 <M x="\boldsymbol{z}"/>를 한 단계에 <M x="\boldsymbol{x}"/>로 바꾸며 encoder도 학습해야 한다. Diffusion model은 encoder를 고정하고, 변환을 각각 Gaussian에 가까운 여러 단계로 나눈다.
            </p>}/>

            <h2>Forward Process</h2>
            <T en={<p>
                Time runs from <M x="t = 0"/> (data) to <M x="t = 1"/> (noise). On a grid of <M x="N"/> levels <M x="t_n = n/N"/>, each step scales the state and adds independent Gaussian noise so that a unit variance is preserved. This is the variance-preserving process:
            </p>} ko={<p>
                시각 <M x="t"/>는 0(데이터)에서 1(noise)로 진행한다. <M x="N"/>개의 단계 <M x="t_n = n/N"/>마다 상태에 상수를 곱하고 독립인 Gaussian noise를 더하여, 분산이 1이면 그대로 유지되게 한다. 이를 variance-preserving process라 한다.
            </p>}/>
            <Equation x="\begin{gathered} q(\boldsymbol{x}_n \mid \boldsymbol{x}_{n-1}) = \mathcal{N}\big(\sqrt{\alpha_n}\, \boldsymbol{x}_{n-1},\; (1 - \alpha_n) I\big), \qquad \alpha_n = \frac{\bar\alpha(t_n)}{\bar\alpha(t_{n-1})}, \\[4pt] \bar\alpha(t) = \exp\!\Big({-\int_0^t} \beta(u)\, du\Big), \qquad \beta(t) = \beta_0 + (\beta_1 - \beta_0)\, t \end{gathered}" terms={[
                ["\\boldsymbol{x}_n", t("state after n steps; x₀ is a data point", "n step 뒤의 상태. x₀는 데이터")],
                ["\\alpha_n", t("fraction of the variance kept in step n", "step n에서 유지되는 분산의 비율")],
                ["\\bar\\alpha(t)", t("new term: product of all factors up to time t, the fraction of the variance that comes from the data", "새로 추가된 항. 시각 t까지의 모든 계수의 곱. 분산 가운데 데이터에서 온 비율")],
                ["\\beta(t)", t("new term: rate of the noise, here with β₀ = 0.1 and β₁ = 20 (Song et al., 2021)", "새로 추가된 항. noise를 더하는 속도. 여기에서는 β₀ = 0.1, β₁ = 20(Song et al., 2021)")],
                ["N", t("number of levels", "단계의 수")],
            ]}/>
            <Theorem title={t("closed-form marginal", "주변분포의 닫힌 형태")}>
                <Equation x="\boldsymbol{x}_t = \sqrt{\bar\alpha(t)}\, \boldsymbol{x}_0 + \sqrt{1 - \bar\alpha(t)}\, \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{0}, I)" terms={[
                    ["\\boldsymbol{x}_t", t("state at one of the levels t", "단계 가운데 하나인 시각 t의 상태")],
                    ["\\boldsymbol{\\epsilon}", t("new term: noise accumulated up to time t, a standard Gaussian vector", "새로 추가된 항. 시각 t까지 누적된 noise. 표준 Gaussian 벡터")],
                    ["\\bar\\alpha(t)", t("fraction of the variance that comes from the data", "분산 가운데 데이터에서 온 비율")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    By induction over the levels. If the statement holds at <M x="n - 1"/>, then <M x="\boldsymbol{x}_n"/> is <M x="\sqrt{\alpha_n \bar\alpha(t_{n-1})}\, \boldsymbol{x}_0"/> plus two independent Gaussian vectors with the variances{" "}
                    <M x="\alpha_n (1 - \bar\alpha(t_{n-1}))"/> and <M x="1 - \alpha_n"/>. Their sum is Gaussian with the variance <M x="1 - \alpha_n \bar\alpha(t_{n-1}) = 1 - \bar\alpha(t_n)"/>.
                </p>} ko={<p>
                    단계에 대한 귀납법을 쓴다. <M x="n - 1"/>에서 성립하면 <M x="\boldsymbol{x}_n"/>은 <M x="\sqrt{\alpha_n \bar\alpha(t_{n-1})}\, \boldsymbol{x}_0"/>에 분산이 각각 <M x="\alpha_n (1 - \bar\alpha(t_{n-1}))"/>과{" "}
                    <M x="1 - \alpha_n"/>인 독립 Gaussian 벡터 두 개를 더한 것이다. 이 합은 분산이 <M x="1 - \alpha_n \bar\alpha(t_{n-1}) = 1 - \bar\alpha(t_n)"/>인 Gaussian이다.
                </p>}/>
            </Proof>
            <T en={<p>
                Training can thus use any noise level without simulating the chain. With the constants above, <M x="\bar\alpha"/> is 0.658 at <M x="t = 0.2"/>, 0.079 at <M x="t = 0.5"/> and <M x="4 \cdot 10^{-5}"/> at <M x="t = 1"/>. The last state is nearly
                independent of the data, so sampling can start from <M x="\mathcal{N}(\boldsymbol{0}, I)"/>.
            </p>} ko={<p>
                따라서 학습할 때 chain을 차례로 계산하지 않고도 임의의 noise 단계를 쓸 수 있다. 위의 상수에서 <M x="\bar\alpha"/>는 <M x="t = 0.2"/>에서 0.658, <M x="t = 0.5"/>에서 0.079, <M x="t = 1"/>에서 <M x="4 \cdot 10^{-5}"/>이다. 마지막 상태는
                데이터와 거의 독립이므로 <M x="\mathcal{N}(\boldsymbol{0}, I)"/>에서 sampling을 시작할 수 있다.
            </p>}/>

            <h2>{t("Training Objective", "학습 목적 함수")}</h2>
            <T en={<p>
                The states <M x="\boldsymbol{x}_1, \dots, \boldsymbol{x}_N"/> are latent variables, and <M x="q"/> is an encoder without parameters. The model defines the reverse chain <M x="p_\theta(\boldsymbol{x}_{n-1} \mid \boldsymbol{x}_n)"/>. Rearranging the evidence lower bound gives, besides two terms at
                the ends of the chain, one divergence per step between this model and the posterior <M x="q(\boldsymbol{x}_{n-1} \mid \boldsymbol{x}_n, \boldsymbol{x}_0)"/>. The rearrangement and the posterior are derived on the{" "}
                <a href={RL}>Diffusion Policy</a> page of the reinforcement learning notes. Both densities are chosen as Gaussians with the same variance, and the model uses the posterior mean with an estimate <M x="\hat{\boldsymbol{x}}_0"/> in place of{" "}
                <M x="\boldsymbol{x}_0"/>.
            </p>} ko={<p>
                상태 <M x="\boldsymbol{x}_1, \dots, \boldsymbol{x}_N"/>이 latent variable이고, <M x="q"/>는 파라미터가 없는 encoder이다. 모델은 reverse chain <M x="p_\theta(\boldsymbol{x}_{n-1} \mid \boldsymbol{x}_n)"/>을 정의한다. Evidence lower bound를 정리하면 chain의 양
                끝에 있는 두 항을 제외하고, step마다 이 모델과 posterior <M x="q(\boldsymbol{x}_{n-1} \mid \boldsymbol{x}_n, \boldsymbol{x}_0)"/> 사이의 divergence가 하나씩 남는다. 이 정리 과정과 posterior의 유도는 강화학습 노트의{" "}
                <a href={`${RL}?lang=ko`}>Diffusion Policy</a> 페이지에 있다. 두 density를 분산이 같은 Gaussian으로 두고, 모델은 posterior의 평균에서 <M x="\boldsymbol{x}_0"/> 대신 추정값 <M x="\hat{\boldsymbol{x}}_0"/>을 쓴다.
            </p>}/>
            <Theorem title={t("terms of the bound", "bound의 각 항")}>
                <Equation x="\begin{aligned} L_n = D_{\mathrm{KL}}\big(q(\boldsymbol{x}_{n-1} \mid \boldsymbol{x}_n, \boldsymbol{x}_0) \,\Vert\, p_\theta(\boldsymbol{x}_{n-1} \mid \boldsymbol{x}_n)\big) &= \tfrac12 \big( \mathrm{SNR}(t_{n-1}) - \mathrm{SNR}(t_n) \big) \lVert \boldsymbol{x}_0 - \hat{\boldsymbol{x}}_0 \rVert^2 \\ &= \tfrac12 \Big( \frac{\mathrm{SNR}(t_{n-1})}{\mathrm{SNR}(t_n)} - 1 \Big) \lVert \boldsymbol{\epsilon} - \hat{\boldsymbol{\epsilon}} \rVert^2 \end{aligned}" terms={[
                    ["L_n", t("term of the negative bound for step n ≥ 2", "음의 bound에서 step n ≥ 2에 해당하는 항")],
                    ["\\mathrm{SNR}(t) = \\tfrac{\\bar\\alpha(t)}{1 - \\bar\\alpha(t)}", t("new term: signal-to-noise ratio at time t, decreasing in t", "새로 추가된 항. 시각 t의 signal-to-noise ratio. t에 대해 감소한다")],
                    ["\\hat{\\boldsymbol{x}}_0", t("estimate of the data point computed from xₙ", "xₙ에서 계산한 데이터의 추정값")],
                    ["\\hat{\\boldsymbol{\\epsilon}}", t("noise that belongs to this estimate by the closed-form marginal", "주변분포의 식에 의해 이 추정값에 대응하는 noise")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Write <M x="s = t_{n-1}"/>, <M x="t = t_n"/> and <M x="\alpha = \bar\alpha(t)/\bar\alpha(s)"/>. The posterior mean depends on <M x="\boldsymbol{x}_0"/> with the coefficient <M x="\sqrt{\bar\alpha(s)}\,(1 - \alpha)/(1 - \bar\alpha(t))"/>, and the
                    posterior variance is <M x="(1 - \bar\alpha(s))(1 - \alpha)/(1 - \bar\alpha(t))"/>. The divergence of two Gaussians with equal variance is the squared distance of the means divided by twice the variance:
                </p>} ko={<p>
                    <M x="s = t_{n-1}"/>, <M x="t = t_n"/>, <M x="\alpha = \bar\alpha(t)/\bar\alpha(s)"/>라 하자. Posterior의 평균에서 <M x="\boldsymbol{x}_0"/>의 계수는 <M x="\sqrt{\bar\alpha(s)}\,(1 - \alpha)/(1 - \bar\alpha(t))"/>이고 분산은{" "}
                    <M x="(1 - \bar\alpha(s))(1 - \alpha)/(1 - \bar\alpha(t))"/>이다. 분산이 같은 두 Gaussian의 divergence는 평균 사이 거리의 제곱을 분산의 두 배로 나눈 값이다.
                </p>}/>
                <Equation x="L_n = \frac{\bar\alpha(s)\,(1 - \alpha)}{2 (1 - \bar\alpha(s))(1 - \bar\alpha(t))} \lVert \boldsymbol{x}_0 - \hat{\boldsymbol{x}}_0 \rVert^2 = \frac12 \left( \frac{\bar\alpha(s)}{1 - \bar\alpha(s)} - \frac{\bar\alpha(t)}{1 - \bar\alpha(t)} \right) \lVert \boldsymbol{x}_0 - \hat{\boldsymbol{x}}_0 \rVert^2" terms={[
                    ["s, t", t("times of the levels n − 1 and n", "단계 n − 1과 n의 시각")],
                    ["\\alpha", t("fraction of the variance kept between s and t", "s와 t 사이에서 유지되는 분산의 비율")],
                    ["\\bar\\alpha", t("fraction of the variance that comes from the data", "분산 가운데 데이터에서 온 비율")],
                    ["\\hat{\\boldsymbol{x}}_0", t("estimate of the data point", "데이터의 추정값")],
                ]}/>
                <T en={<p>
                    For the same <M x="\boldsymbol{x}_t"/>, the marginal gives <M x="\sqrt{\bar\alpha(t)}\,(\boldsymbol{x}_0 - \hat{\boldsymbol{x}}_0) = -\sqrt{1 - \bar\alpha(t)}\,(\boldsymbol{\epsilon} - \hat{\boldsymbol{\epsilon}})"/>, so{" "}
                    <M x="\lVert \boldsymbol{x}_0 - \hat{\boldsymbol{x}}_0 \rVert^2 = \lVert \boldsymbol{\epsilon} - \hat{\boldsymbol{\epsilon}} \rVert^2 / \mathrm{SNR}(t)"/>.
                </p>} ko={<p>
                    같은 <M x="\boldsymbol{x}_t"/>에 대해 주변분포의 식에서 <M x="\sqrt{\bar\alpha(t)}\,(\boldsymbol{x}_0 - \hat{\boldsymbol{x}}_0) = -\sqrt{1 - \bar\alpha(t)}\,(\boldsymbol{\epsilon} - \hat{\boldsymbol{\epsilon}})"/>이므로{" "}
                    <M x="\lVert \boldsymbol{x}_0 - \hat{\boldsymbol{x}}_0 \rVert^2 = \lVert \boldsymbol{\epsilon} - \hat{\boldsymbol{\epsilon}} \rVert^2 / \mathrm{SNR}(t)"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The first form is due to Kingma et al. (2021). It shows that the bound depends on the schedule only through the signal-to-noise ratio. Ho et al. (2020) let the network predict the noise and drop the factor in front of the squared error:
            </p>} ko={<p>
                첫째 형태는 Kingma et al.(2021)의 결과로, bound가 schedule에 signal-to-noise ratio를 통해서만 의존함을 보인다. Ho et al.(2020)은 network가 noise를 예측하게 하고 squared error 앞의 계수를 제거했다.
            </p>}/>
            <Equation x="L_{\text{simple}}(\theta) = \mathbb{E}_{t,\, \boldsymbol{x}_0,\, \boldsymbol{\epsilon}} \Big\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\big( \sqrt{\bar\alpha(t)}\, \boldsymbol{x}_0 + \sqrt{1 - \bar\alpha(t)}\, \boldsymbol{\epsilon},\; t \big) \Big\rVert^2, \qquad t \sim \mathcal{U}(0, 1)" terms={[
                ["\\boldsymbol{\\epsilon}_\\theta", t("new term: network that predicts the noise from the noisy point and the time", "새로 추가된 항. noise가 섞인 점과 시각에서 noise를 예측하는 network")],
                ["\\boldsymbol{\\epsilon}", t("noise that was added", "더해진 noise")],
                ["\\boldsymbol{x}_0", t("data point", "데이터")],
                ["\\bar\\alpha(t)", t("fraction of the variance that comes from the data", "분산 가운데 데이터에서 온 비율")],
                ["\\mathcal{U}(0, 1)", t("uniform distribution of the time", "시각의 균등분포")],
            ]}/>
            <table>
                <caption>{t("Table 1. Factor of the squared noise error in the bound for N = 100 levels. The simple loss uses the factor 1 at every level", "표 1. 단계 수가 N = 100일 때 bound에서 noise의 squared error에 붙는 계수. Simple loss에서는 모든 단계의 계수가 1이다")}</caption>
                <thead><tr><th><M x="t_n"/></th><th>0.05</th><th>0.2</th><th>0.5</th><th>0.8</th><th>1</th></tr></thead>
                <tbody>
                    <tr><th><M x="\bar\alpha(t_n)"/></th><td>0.971</td><td>0.658</td><td>0.079</td><td>0.0016</td><td>0.00004</td></tr>
                    <tr><th>{t("factor", "계수")}</th><td>0.254</td><td>0.064</td><td>0.057</td><td>0.086</td><td>0.110</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Relative to the bound, the simple loss gives less weight to small noise levels. The minimizer of a squared error is a conditional mean at every <M x="t"/> separately, so with an unlimited network the factor does not change the solution. For a finite network it determines how the capacity is divided among the noise levels. Ho et al. (2020) report better samples and a lower
                likelihood with the simple loss.
            </p>} ko={<p>
                Simple loss는 bound에 비해 작은 noise 단계에 작은 weight를 준다. Squared error의 최소점은 각 <M x="t"/>에서 따로 정해지는 조건부 평균이므로, network의 표현력에 제한이 없으면 계수가 해를 바꾸지 않는다. 유한한 network에서는 계수가 noise 단계 사이에 표현력을
                배분하는 방식을 정한다. Ho et al.(2020)은 simple loss를 쓰면 sample의 품질이 좋아지고 likelihood는 낮아진다고 보고한다.
            </p>}/>

            <h2>{t("Noise Prediction and Score", "Noise 예측과 score")}</h2>
            <T en={<p>
                The gradient <M x="\nabla_{\boldsymbol{x}} \log q_t(\boldsymbol{x})"/> of the log-density of <M x="\boldsymbol{x}_t"/> is called the score. It points in the direction in which the density increases and does not depend on the normalizing constant. The next result is the part of denoising score
                matching (Vincent, 2011) that is needed here.
            </p>} ko={<p>
                <M x="\boldsymbol{x}_t"/>의 log-density의 gradient <M x="\nabla_{\boldsymbol{x}} \log q_t(\boldsymbol{x})"/>를 score라 한다. Score는 density가 증가하는 방향을 가리키며 정규화 상수에 의존하지 않는다. 다음은 denoising score
                matching(Vincent, 2011) 가운데 여기에서 필요한 결과이다.
            </p>}/>
            <Theorem title={t("optimal noise prediction", "최적의 noise 예측")}>
                <T en={<p>For every <M x="t > 0"/> the minimizer of the simple loss is</p>} ko={<p>모든 <M x="t > 0"/>에서 simple loss의 최소점은 다음과 같다.</p>}/>
                <Equation x="\boldsymbol{\epsilon}^*(\boldsymbol{x}, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \boldsymbol{x}_t = \boldsymbol{x}] = -\sqrt{1 - \bar\alpha(t)}\; \nabla_{\boldsymbol{x}} \log q_t(\boldsymbol{x})" terms={[
                    ["\\boldsymbol{\\epsilon}^*", t("new term: optimal noise prediction", "새로 추가된 항. 최적의 noise 예측")],
                    ["q_t", t("density of x at time t", "시각 t에서 x의 density")],
                    ["\\nabla_{\\boldsymbol{x}} \\log q_t", t("new term: score at time t", "새로 추가된 항. 시각 t의 score")],
                    ["\\bar\\alpha(t)", t("fraction of the variance that comes from the data", "분산 가운데 데이터에서 온 비율")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    For fixed <M x="t"/>, <M x="\mathbb{E}\lVert \boldsymbol{\epsilon} - f(\boldsymbol{x}_t) \rVert^2 = \mathbb{E}\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}^*(\boldsymbol{x}_t) \rVert^2 + \mathbb{E}\lVert \boldsymbol{\epsilon}^*(\boldsymbol{x}_t) - f(\boldsymbol{x}_t) \rVert^2"/>, because the
                    cross term has the conditional mean 0. This gives the first equality. For the second, differentiate <M x="q_t(\boldsymbol{x}) = \int q_0(\boldsymbol{x}_0)\, \mathcal{N}(\boldsymbol{x};\, \sqrt{\bar\alpha}\, \boldsymbol{x}_0,\, (1 - \bar\alpha) I)\, d\boldsymbol{x}_0"/> under the integral:
                </p>} ko={<p>
                    <M x="t"/>를 고정하면 교차항의 조건부 평균이 0이므로 <M x="\mathbb{E}\lVert \boldsymbol{\epsilon} - f(\boldsymbol{x}_t) \rVert^2 = \mathbb{E}\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}^*(\boldsymbol{x}_t) \rVert^2 + \mathbb{E}\lVert \boldsymbol{\epsilon}^*(\boldsymbol{x}_t) - f(\boldsymbol{x}_t) \rVert^2"/>이다.
                    여기에서 첫째 등식을 얻는다. 둘째 등식을 위해 <M x="q_t(\boldsymbol{x}) = \int q_0(\boldsymbol{x}_0)\, \mathcal{N}(\boldsymbol{x};\, \sqrt{\bar\alpha}\, \boldsymbol{x}_0,\, (1 - \bar\alpha) I)\, d\boldsymbol{x}_0"/>를 적분 안에서 미분한다.
                </p>}/>
                <Equation x="\begin{aligned} \frac{\nabla q_t(\boldsymbol{x})}{q_t(\boldsymbol{x})} &= \int \frac{q_0(\boldsymbol{x}_0)\, \mathcal{N}(\boldsymbol{x};\, \sqrt{\bar\alpha}\, \boldsymbol{x}_0, (1 - \bar\alpha) I)}{q_t(\boldsymbol{x})} \left( -\frac{\boldsymbol{x} - \sqrt{\bar\alpha}\, \boldsymbol{x}_0}{1 - \bar\alpha} \right) d\boldsymbol{x}_0 \\ &= \mathbb{E}\!\left[ -\frac{\boldsymbol{\epsilon}}{\sqrt{1 - \bar\alpha}} \,\Big|\, \boldsymbol{x}_t = \boldsymbol{x} \right] \end{aligned}" terms={[
                    ["q_0", t("density of the data", "데이터의 density")],
                    ["\\mathcal{N}(\\boldsymbol{x}; \\boldsymbol{m}, V)", t("Gaussian density with mean m and covariance V at x", "평균이 m, 공분산이 V인 Gaussian의 x에서의 density")],
                    ["\\boldsymbol{\\epsilon}", t("noise that connects x₀ with x", "x₀와 x를 잇는 noise")],
                    ["\\bar\\alpha", t("fraction of the variance that comes from the data at time t", "시각 t의 분산 가운데 데이터에서 온 비율")],
                ]}/>
                <T en={<p>
                    The first factor under the integral is the posterior density of <M x="\boldsymbol{x}_0"/> given <M x="\boldsymbol{x}_t = \boldsymbol{x}"/>, and <M x="\boldsymbol{x} - \sqrt{\bar\alpha}\, \boldsymbol{x}_0 = \sqrt{1 - \bar\alpha}\, \boldsymbol{\epsilon}"/>.
                </p>} ko={<p>
                    적분 안의 첫째 인수는 <M x="\boldsymbol{x}_t = \boldsymbol{x}"/>일 때 <M x="\boldsymbol{x}_0"/>의 posterior density이고, <M x="\boldsymbol{x} - \sqrt{\bar\alpha}\, \boldsymbol{x}_0 = \sqrt{1 - \bar\alpha}\, \boldsymbol{\epsilon}"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                With <M x="\boldsymbol{s}_\theta = -\boldsymbol{\epsilon}_\theta/\sqrt{1 - \bar\alpha}"/>, the proof also shows that the simple loss equals <M x="\mathbb{E}\big[(1 - \bar\alpha)\, \lVert \boldsymbol{s}_\theta - \nabla \log q_t \rVert^2\big]"/> up to a constant. The unknown score is thus learned by a
                regression whose targets are known. The constant <M x="\mathbb{E}\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}^* \rVert^2"/> is positive. The training loss therefore does not approach 0 even for a perfect network, and its value alone does not measure the quality of the model.
            </p>} ko={<p>
                <M x="\boldsymbol{s}_\theta = -\boldsymbol{\epsilon}_\theta/\sqrt{1 - \bar\alpha}"/>로 두면, simple loss는 상수를 제외하고 <M x="\mathbb{E}\big[(1 - \bar\alpha)\, \lVert \boldsymbol{s}_\theta - \nabla \log q_t \rVert^2\big]"/>과 같다. 따라서 알 수 없는 score를 target이 알려진
                regression으로 학습할 수 있다. 상수 <M x="\mathbb{E}\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}^* \rVert^2"/>은 양수이다. 그러므로 완전한 network에서도 학습 loss는 0에 가까워지지 않으며, loss의 값만으로는 모델의 품질을 알 수 없다.
            </p>}/>

            <h2>{t("Reverse Process in Continuous Time", "연속 시간의 reverse process")}</h2>
            <T en={<p>
                For <M x="N \to \infty"/> the forward chain becomes a stochastic differential equation (SDE), since <M x="\alpha_n \approx 1 - \beta/N"/> and <M x="\sqrt{\alpha_n} \approx 1 - \beta/(2N)"/> (Song et al., 2021):
            </p>} ko={<p>
                <M x="\alpha_n \approx 1 - \beta/N"/>, <M x="\sqrt{\alpha_n} \approx 1 - \beta/(2N)"/>이므로 <M x="N \to \infty"/>이면 forward chain은 stochastic differential equation(SDE)이 된다(Song et al., 2021).
            </p>}/>
            <Equation x="d\boldsymbol{x} = -\tfrac12 \beta(t)\, \boldsymbol{x}\, dt + \sqrt{\beta(t)}\, d\boldsymbol{w}" terms={[
                ["\\beta(t)", t("rate of the noise", "noise를 더하는 속도")],
                ["\\boldsymbol{w}", t("Brownian motion; its increment over dt has the variance dt in every component", "Brownian motion. dt 동안의 증분은 성분마다 분산이 dt이다")],
            ]}/>
            <Theorem title={t("reverse processes with equal marginals", "주변분포가 같은 reverse process")}>
                <T en={<p>
                    Let <M x="\tau = 1 - t"/> run from noise to data, let <M x="\eta \ge 0"/>, and let <M x="\boldsymbol{x}"/> start with the density <M x="q_1"/>. If the equation has a unique solution, then the process
                </p>} ko={<p>
                    <M x="\tau = 1 - t"/>가 noise에서 데이터 방향으로 증가하고, <M x="\eta \ge 0"/>이며, <M x="\boldsymbol{x}"/>가 density <M x="q_1"/>에서 시작한다고 하자. 방정식의 해가 유일하면 다음 process는
                </p>}/>
                <Equation x="d\boldsymbol{x} = \Big[ \tfrac12 \beta(t)\, \boldsymbol{x} + \tfrac{1 + \eta^2}{2}\, \beta(t)\, \nabla \log q_t(\boldsymbol{x}) \Big] d\tau + \eta \sqrt{\beta(t)}\, d\boldsymbol{w}" terms={[
                    ["\\tau", t("time of the reverse process, 1 − t", "reverse process의 시간. 1 − t")],
                    ["\\eta", t("new term: amount of noise; 0 is the probability flow ODE, 1 the reverse SDE of Anderson (1982)", "새로 추가된 항. noise의 크기. 0이면 probability flow ODE, 1이면 Anderson(1982)의 reverse SDE")],
                    ["\\nabla \\log q_t", t("score of the forward process at time t", "시각 t에서 forward process의 score")],
                    ["\\beta(t),\\, \\boldsymbol{w}", t("rate of the noise and Brownian motion", "noise를 더하는 속도와 Brownian motion")],
                ]}/>
                <T en={<p>has the density <M x="q_t"/> at every time.</p>} ko={<p>모든 시각에서 density가 <M x="q_t"/>이다.</p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Let <M x="\varphi"/> be a smooth test function with compact support. For the forward process, Itô's formula gives the first equality below. Integration by parts, <M x="\int q_t\, \Delta\varphi = -\int \nabla\varphi^\top \nabla q_t = -\mathbb{E}[\nabla\varphi^\top \nabla \log q_t]"/>, gives the second:
                </p>} ko={<p>
                    <M x="\varphi"/>를 compact support를 갖는 매끄러운 test function이라 하자. Forward process에 Itô's formula를 적용하면 아래의 첫째 등식을 얻는다. 부분적분 <M x="\int q_t\, \Delta\varphi = -\int \nabla\varphi^\top \nabla q_t = -\mathbb{E}[\nabla\varphi^\top \nabla \log q_t]"/>에서 둘째 등식을 얻는다.
                </p>}/>
                <Equation x="\begin{gathered} \frac{d}{dt} \mathbb{E}[\varphi(\boldsymbol{x}_t)] = \mathbb{E}\big[ -\tfrac12 \beta\, \nabla\varphi^\top \boldsymbol{x}_t + \tfrac12 \beta\, \Delta\varphi \big] = \mathbb{E}\big[ \nabla\varphi^\top \boldsymbol{v}(\boldsymbol{x}_t, t) \big], \\ \boldsymbol{v} = -\tfrac12 \beta \big( \boldsymbol{x} + \nabla \log q_t \big) \end{gathered}" terms={[
                    ["\\varphi", t("smooth test function", "매끄러운 test function")],
                    ["\\Delta\\varphi", t("Laplacian, the sum of the second derivatives", "Laplacian. 이계도함수의 합")],
                    ["\\boldsymbol{v}", t("new term: velocity of the probability flow", "새로 추가된 항. probability flow의 velocity")],
                    ["\\beta", t("rate of the noise at time t", "시각 t에서 noise를 더하는 속도")],
                ]}/>
                <T en={<p>
                    For the process of the theorem, the drift is <M x="-\boldsymbol{v} + \tfrac{\eta^2}{2} \beta \nabla \log q_t"/>. Suppose its density at a time is <M x="q_t"/>. The same two steps give
                </p>} ko={<p>
                    정리의 process에서 drift는 <M x="-\boldsymbol{v} + \tfrac{\eta^2}{2} \beta \nabla \log q_t"/>이다. 어떤 시각에 density가 <M x="q_t"/>라고 하면 같은 계산으로 다음을 얻는다.
                </p>}/>
                <Equation x="\frac{d}{d\tau} \mathbb{E}[\varphi(\boldsymbol{x})] = \mathbb{E}\big[ {-\nabla\varphi^\top \boldsymbol{v}} + \tfrac{\eta^2}{2} \beta\, \nabla\varphi^\top \nabla \log q_t + \tfrac{\eta^2}{2} \beta\, \Delta\varphi \big] = -\mathbb{E}\big[ \nabla\varphi^\top \boldsymbol{v} \big]" terms={[
                    ["\\tau", t("time of the reverse process", "reverse process의 시간")],
                    ["\\eta", t("amount of noise", "noise의 크기")],
                    ["\\boldsymbol{v}", t("velocity of the probability flow", "probability flow의 velocity")],
                    ["\\varphi, \\beta, q_t", t("test function, rate of the noise and density of the forward process", "test function, noise를 더하는 속도, forward process의 density")],
                ]}/>
                <T en={<p>
                    The terms with <M x="\eta"/> cancel by the same integration by parts. Since <M x="d\tau = -dt"/>, the family <M x="q_{1-\tau}"/> satisfies the evolution equation of the reverse process. Both start from <M x="q_1"/>, so by uniqueness they agree at all times.
                </p>} ko={<p>
                    <M x="\eta"/>가 있는 항은 같은 부분적분에 의해 상쇄된다. <M x="d\tau = -dt"/>이므로 <M x="q_{1-\tau}"/>는 reverse process의 density가 만족하는 방정식을 만족한다. 둘 다 <M x="q_1"/>에서 시작하므로 유일성에 의해 모든 시각에서 같다.
                </p>}/>
            </Proof>
            <T en={<p>
                The processes differ in their paths. For <M x="\eta = 0"/> the state is a deterministic function of the initial noise, the map is invertible, and neighboring starting points stay close together. For <M x="\eta > 0"/>, the noise is added and removed repeatedly. Only the marginal
                distributions coincide, and only if the score is exact and the equation is solved exactly.
            </p>} ko={<p>
                각 process의 경로는 서로 다르다. <M x="\eta = 0"/>이면 상태는 처음 noise의 deterministic 함수이고, 이 변환은 가역이며, 가까운 시작점은 계속 가까이 있다. <M x="\eta > 0"/>이면 noise를 더하고 제거하는 과정이 반복된다. 같은 것은 주변분포뿐이며, score가 정확하고
                방정식을 정확히 풀 때에만 같다.
            </p>}/>

            <h2>DDIM</h2>
            <T en={<p>
                Song et al. (2020) give a sampling step between arbitrary times <M x="t > s"/>. It first estimates the data point and then returns to the noise level <M x="s"/>:
            </p>} ko={<p>
                Song et al.(2020)은 임의의 두 시각 <M x="t > s"/> 사이의 sampling step을 제시한다. 먼저 데이터를 추정한 뒤 noise 단계 <M x="s"/>로 돌아간다.
            </p>}/>
            <Equation x="\begin{gathered} \boldsymbol{x}_s = \sqrt{\bar\alpha(s)}\, \hat{\boldsymbol{x}}_0 + \sqrt{1 - \bar\alpha(s) - \sigma^2}\; \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t) + \sigma \boldsymbol{z}, \qquad \hat{\boldsymbol{x}}_0 = \frac{\boldsymbol{x}_t - \sqrt{1 - \bar\alpha(t)}\, \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t)}{\sqrt{\bar\alpha(t)}}, \\[4pt] \sigma^2 = \eta^2\, \frac{1 - \bar\alpha(s)}{1 - \bar\alpha(t)} \left( 1 - \frac{\bar\alpha(t)}{\bar\alpha(s)} \right) \end{gathered}" terms={[
                ["\\hat{\\boldsymbol{x}}_0", t("estimate of the data point", "데이터의 추정값")],
                ["\\sigma", t("standard deviation of the fresh noise; for η = 1 that of the posterior", "새로 더하는 noise의 표준편차. η = 1이면 posterior의 표준편차")],
                ["\\eta", t("amount of noise; η = 0 is DDIM, η = 1 ancestral sampling", "noise의 크기. η = 0이면 DDIM, η = 1이면 ancestral sampling")],
                ["\\boldsymbol{z}", t("standard Gaussian vector, independent of all others", "다른 변수와 독립인 표준 Gaussian 벡터")],
                ["\\boldsymbol{\\epsilon}_\\theta", t("predicted noise", "예측한 noise")],
            ]}/>
            <T en={<p>
                The <a href={RL}>Diffusion Policy</a> page derives this step from the condition that the marginals are preserved. In continuous time it has another meaning.
            </p>} ko={<p>
                <a href={`${RL}?lang=ko`}>Diffusion Policy</a> 페이지에서는 주변분포가 유지된다는 조건으로 이 step을 유도한다. 연속 시간에서는 다음과 같이 해석할 수 있다.
            </p>}/>
            <Theorem title={t("DDIM is an Euler step of the probability flow ODE", "DDIM은 probability flow ODE의 Euler step")}>
                <T en={<p>
                    In the coordinates <M x="\bar{\boldsymbol{x}} = \boldsymbol{x}/\sqrt{\bar\alpha}"/> and <M x="\varsigma = \sqrt{(1 - \bar\alpha)/\bar\alpha}"/> the probability flow ODE is <M x="d\bar{\boldsymbol{x}}/d\varsigma = \boldsymbol{\epsilon}^*(\boldsymbol{x}, t)"/>. One Euler step in{" "}
                    <M x="\varsigma"/> is the DDIM step with <M x="\eta = 0"/>.
                </p>} ko={<p>
                    좌표 <M x="\bar{\boldsymbol{x}} = \boldsymbol{x}/\sqrt{\bar\alpha}"/>, <M x="\varsigma = \sqrt{(1 - \bar\alpha)/\bar\alpha}"/>에서 probability flow ODE는 <M x="d\bar{\boldsymbol{x}}/d\varsigma = \boldsymbol{\epsilon}^*(\boldsymbol{x}, t)"/>이다. <M x="\varsigma"/>에 대한
                    Euler step 하나는 <M x="\eta = 0"/>인 DDIM step이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    From <M x="d\bar\alpha/dt = -\beta \bar\alpha"/> follows <M x="d(\bar\alpha^{-1/2})/dt = \tfrac{\beta}{2} \bar\alpha^{-1/2}"/>, which cancels the linear part of <M x="d\boldsymbol{x}/dt = \boldsymbol{v}"/>. The remaining term is{" "}
                    <M x="d\bar{\boldsymbol{x}}/dt = -\tfrac{\beta}{2} \bar\alpha^{-1/2}\, \nabla \log q_t = \tfrac{\beta}{2}\, \boldsymbol{\epsilon}^* / \sqrt{\bar\alpha (1 - \bar\alpha)}"/>. Differentiating <M x="\varsigma^2 = 1/\bar\alpha - 1"/> gives{" "}
                    <M x="d\varsigma/dt = \beta/(2 \bar\alpha \varsigma) = \tfrac{\beta}{2} / \sqrt{\bar\alpha (1 - \bar\alpha)}"/>. The quotient is <M x="\boldsymbol{\epsilon}^*"/>. The Euler step{" "}
                    <M x="\bar{\boldsymbol{x}}_s = \bar{\boldsymbol{x}}_t + (\varsigma_s - \varsigma_t)\, \boldsymbol{\epsilon}_\theta"/>, multiplied by <M x="\sqrt{\bar\alpha(s)}"/>, is the DDIM step, because{" "}
                    <M x="\bar{\boldsymbol{x}}_t - \varsigma_t \boldsymbol{\epsilon}_\theta = \hat{\boldsymbol{x}}_0"/>.
                </p>} ko={<p>
                    <M x="d\bar\alpha/dt = -\beta \bar\alpha"/>이므로 <M x="d(\bar\alpha^{-1/2})/dt = \tfrac{\beta}{2} \bar\alpha^{-1/2}"/>이고, 이것이 <M x="d\boldsymbol{x}/dt = \boldsymbol{v}"/>의 선형 항을 상쇄한다. 남는 항은{" "}
                    <M x="d\bar{\boldsymbol{x}}/dt = -\tfrac{\beta}{2} \bar\alpha^{-1/2}\, \nabla \log q_t = \tfrac{\beta}{2}\, \boldsymbol{\epsilon}^* / \sqrt{\bar\alpha (1 - \bar\alpha)}"/>이다. <M x="\varsigma^2 = 1/\bar\alpha - 1"/>을 미분하면{" "}
                    <M x="d\varsigma/dt = \beta/(2 \bar\alpha \varsigma) = \tfrac{\beta}{2} / \sqrt{\bar\alpha (1 - \bar\alpha)}"/>이다. 두 식의 비는 <M x="\boldsymbol{\epsilon}^*"/>이다.{" "}
                    <M x="\bar{\boldsymbol{x}}_t - \varsigma_t \boldsymbol{\epsilon}_\theta = \hat{\boldsymbol{x}}_0"/>이므로, Euler step <M x="\bar{\boldsymbol{x}}_s = \bar{\boldsymbol{x}}_t + (\varsigma_s - \varsigma_t)\, \boldsymbol{\epsilon}_\theta"/>에{" "}
                    <M x="\sqrt{\bar\alpha(s)}"/>를 곱하면 DDIM step이 된다.
                </p>}/>
            </Proof>
            <Example title={t("Gaussian data", "Gaussian 데이터")}>
                <T en={<p>
                    Let <M x="d = 1"/> and <M x="q_0 = \mathcal{N}(0, c^2)"/> with <M x="c = 0.5"/>. Then <M x="q_t = \mathcal{N}(0, v(t))"/> with <M x="v = \bar\alpha c^2 + 1 - \bar\alpha"/>, the score is <M x="-x/v"/>, and <M x="\epsilon^* = \sqrt{1 - \bar\alpha}\, x/v"/>. The
                    probability flow ODE is <M x="\dot x = \tfrac{\beta}{2} x (1 - v)/v"/>. Since <M x="\dot v = \beta(1 - v)"/>, its solution is <M x="x(t) = x(1) \sqrt{v(t)/v(1)}"/>. The start <M x="x(1) = 1"/> therefore ends at 0.500. DDIM with four steps gives:
                </p>} ko={<p>
                    <M x="d = 1"/>, <M x="q_0 = \mathcal{N}(0, c^2)"/>, <M x="c = 0.5"/>라 하자. 그러면 <M x="v = \bar\alpha c^2 + 1 - \bar\alpha"/>일 때 <M x="q_t = \mathcal{N}(0, v(t))"/>이고, score는 <M x="-x/v"/>,{" "}
                    <M x="\epsilon^* = \sqrt{1 - \bar\alpha}\, x/v"/>이다. Probability flow ODE는 <M x="\dot x = \tfrac{\beta}{2} x (1 - v)/v"/>이다. <M x="\dot v = \beta(1 - v)"/>이므로 해는 <M x="x(t) = x(1) \sqrt{v(t)/v(1)}"/>이다. 따라서 <M x="x(1) = 1"/>에서 시작하면
                    0.500에 도달한다. DDIM을 네 step 적용한 결과는 다음과 같다.
                </p>}/>
                <table>
                    <thead><tr><th><M x="t"/></th><th>1</th><th>0.75</th><th>0.5</th><th>0.25</th><th>0</th></tr></thead>
                    <tbody>
                        <tr><th><M x="x"/> (DDIM)</th><td>1.0000</td><td>0.9984</td><td>0.9631</td><td>0.7301</td><td>0.2175</td></tr>
                        <tr><th><M x="x"/> ({t("exact", "정확한 값")})</th><td>1.0000</td><td>0.9987</td><td>0.9699</td><td>0.7793</td><td>0.5000</td></tr>
                    </tbody>
                </table>
                <T en={<p>
                    The error arises in the last steps, where the variance of the data and of the noise are of similar size. With 16, 64 and 256 steps the end point is 0.4153, 0.4774 and 0.4942. The error decreases in proportion to the step length, as expected for Euler's method. The sampler with few steps thus
                    generates a distribution that is too narrow.
                </p>} ko={<p>
                    오차는 데이터의 분산과 noise의 분산이 비슷해지는 마지막 step에서 생긴다. 16, 64, 256 step의 끝점은 각각 0.4153, 0.4774, 0.4942이다. 오차는 Euler's method에서 예상되는 대로 step의 길이에 비례하여 감소한다. 즉 step이 적은 sampler는 폭이 너무 좁은 분포를
                    생성한다.
                </p>}/>
            </Example>

            <h2>Classifier-Free Guidance</h2>
            <T en={<p>
                A conditional model receives <M x="c"/> as a further input, <M x="\boldsymbol{\epsilon}_\theta(\boldsymbol{x}, t, c)"/>. Ho and Salimans (2022) also train the same network without the condition by replacing <M x="c"/> with an empty symbol <M x="\varnothing"/> in a fraction of
                the examples, here 10%. Sampling then uses the extrapolation
            </p>} ko={<p>
                조건부 모델은 <M x="c"/>를 추가 입력으로 받는다. 이를 <M x="\boldsymbol{\epsilon}_\theta(\boldsymbol{x}, t, c)"/>로 쓴다. Ho and Salimans(2022)는 일부 example에서, 여기에서는 10%에서, <M x="c"/>를 빈 기호 <M x="\varnothing"/>로 바꾸어 같은 network를 조건 없이도
                학습한다. Sampling에는 두 예측의 외삽을 쓴다.
            </p>}/>
            <Equation x="\tilde{\boldsymbol{\epsilon}} = (1 + w)\, \boldsymbol{\epsilon}_\theta(\boldsymbol{x}, t, c) - w\, \boldsymbol{\epsilon}_\theta(\boldsymbol{x}, t, \varnothing)" terms={[
                ["\\tilde{\\boldsymbol{\\epsilon}}", t("new term: guided noise prediction, used in place of the network output", "새로 추가된 항. network의 출력 대신 쓰는, guidance를 적용한 noise 예측")],
                ["w", t("new term: guidance strength; 0 is the conditional model", "새로 추가된 항. guidance의 세기. 0이면 조건부 모델 그대로이다")],
                ["c, \\varnothing", t("condition and empty symbol", "조건과 빈 기호")],
            ]}/>
            <T en={<p>
                Bayes' rule explains the effect. Since <M x="q_t(c \mid \boldsymbol{x}) \propto q_t(\boldsymbol{x} \mid c)/q_t(\boldsymbol{x})"/> as a function of <M x="\boldsymbol{x}"/>, the difference of the two scores is the gradient of a classifier for noisy points:
            </p>} ko={<p>
                이 식의 효과는 Bayes' rule로 설명할 수 있다. <M x="\boldsymbol{x}"/>의 함수로서 <M x="q_t(c \mid \boldsymbol{x}) \propto q_t(\boldsymbol{x} \mid c)/q_t(\boldsymbol{x})"/>이므로, 두 score의 차는 noise가 섞인 점에 대한 classifier의 gradient이다.
            </p>}/>
            <Equation x="-\frac{\tilde{\boldsymbol{\epsilon}}}{\sqrt{1 - \bar\alpha(t)}} = \nabla \log q_t(\boldsymbol{x} \mid c) + w\, \nabla \log q_t(c \mid \boldsymbol{x})" terms={[
                ["q_t(\\boldsymbol{x} \\mid c)", t("density of the noisy points with the condition c", "조건이 c인, noise가 섞인 점의 density")],
                ["q_t(c \\mid \\boldsymbol{x})", t("probability of the condition given the noisy point", "noise가 섞인 점이 주어졌을 때 조건의 확률")],
                ["w", t("guidance strength", "guidance의 세기")],
                ["\\bar\\alpha(t)", t("fraction of the variance that comes from the data", "분산 가운데 데이터에서 온 비율")],
            ]}/>
            <T en={<p>
                For <M x="w > 0"/> samples move to regions that are typical of <M x="c"/> and atypical of the other conditions. At each fixed <M x="t"/> the guided field is the score of a density proportional to{" "}
                <M x="q_t(\boldsymbol{x} \mid c)^{1+w}\, q_t(\boldsymbol{x})^{-w}"/>. These densities are not the marginals of a forward process that starts from the tilted data density <M x="q_0(\boldsymbol{x} \mid c)^{1+w}\, q_0(\boldsymbol{x})^{-w}"/>. The theorem on the
                reverse process then does not apply, and the sampler does not generate the tilted density (Bradley and Nakkiran, 2024). A Gaussian example shows the difference. Let the conditional data have the variance 1, the unconditional data the variance 2, and let noise of variance 1 be added. For{" "}
                <M x="w = 1"/> the tilted data density has the precision <M x="2/1 - 1/2 = 1.5"/>, so its noisy version has the variance <M x="1/1.5 + 1 = 1.667"/>. The guided field at this noise level is the score of a Gaussian with the precision{" "}
                <M x="2/2 - 1/3 = 0.667"/>, that is the variance 1.5.
            </p>} ko={<p>
                <M x="w > 0"/>이면 sample은 <M x="c"/>에서는 흔하고 다른 조건에서는 드문 영역으로 이동한다. 각각의 고정된 <M x="t"/>에서 guidance를 적용한 field는 <M x="q_t(\boldsymbol{x} \mid c)^{1+w}\, q_t(\boldsymbol{x})^{-w}"/>에 비례하는 density의 score이다. 그러나
                이 density들은 <M x="q_0(\boldsymbol{x} \mid c)^{1+w}\, q_0(\boldsymbol{x})^{-w}"/>에 비례하는 데이터 density에서 시작한 forward process의 주변분포가 아니다. 따라서 reverse process에 대한 정리를 적용할 수 없고, sampler는 이 데이터 density를 생성하지
                않는다(Bradley and Nakkiran, 2024). Gaussian의 예에서 차이를 확인할 수 있다. 조건부 데이터의 분산이 1, 조건 없는 데이터의 분산이 2이고, 분산이 1인 noise를 더한다고 하자. <M x="w = 1"/>이면 위 데이터 density의 precision은{" "}
                <M x="2/1 - 1/2 = 1.5"/>이므로 noise를 더한 분포의 분산은 <M x="1/1.5 + 1 = 1.667"/>이다. 이 noise 단계에서 guidance를 적용한 field는 precision이 <M x="2/2 - 1/3 = 0.667"/>, 즉 분산이 1.5인 Gaussian의 score이다.
            </p>}/>

            <Algorithm code={`# a(t): fraction of the variance that comes from the data
def train_step(x0, c, θ):
    t ~ uniform(0, 1)                             # 1
    ε ~ N(0, I)
    c ← ∅ with probability 0.1
    x ← sqrt(a(t)) · x0 + sqrt(1 - a(t)) · ε
    return adam(θ, ∇ mean((ε - ε_θ(x, t, c))²))   # 2

def sample(c, w, η, steps):
    x ~ N(0, I)
    for t, s in pairs(linspace(1, 0, steps + 1)): # 3
        e ← (1 + w) · ε_θ(x, t, c) - w · ε_θ(x, t, ∅)
        x0_est ← (x - sqrt(1 - a(t)) · e) / sqrt(a(t))    # 4
        σ ← η · sqrt((1 - a(s)) / (1 - a(t)) · (1 - a(t) / a(s)))
        x ← sqrt(a(s)) · x0_est + sqrt(1 - a(s) - σ²) · e + σ · N(0, I)
    return x`} steps={[
                {en: <>Every example of a batch receives its own noise level. One training step costs one forward and one backward pass, independent of the number of levels.</>,
                    ko: <>Batch의 example마다 noise 단계를 따로 추출한다. 학습 step 하나의 비용은 단계의 수와 관계없이 forward pass와 backward pass 한 번씩이다.</>},
                {en: <>Sampling uses a running average of the weights over the training steps (decay 0.999), which reduces the noise of the last gradient steps.</>,
                    ko: <>Sampling에는 학습 step에 대한 weight의 이동 평균(decay 0.999)을 쓴다. 마지막 gradient step들의 noise가 줄어든다.</>},
                {en: <>The number of steps can differ from training, since the network was trained for all <M x="t"/>. Each step needs one evaluation of the network, or two with guidance.</>,
                    ko: <>Network를 모든 <M x="t"/>에 대해 학습했으므로 step 수는 학습과 다르게 정할 수 있다. Step마다 network를 한 번, guidance를 쓰면 두 번 계산한다.</>},
                {en: <>At <M x="t = 1"/> the divisor is <M x="\sqrt{\bar\alpha(1)} = 0.0066"/>, so an error of the prediction is amplified by 152 in <M x="\hat{\boldsymbol{x}}_0"/>. The next line multiplies by the small factor <M x="\sqrt{\bar\alpha(s)}"/>, and the state stays bounded. A schedule with{" "}
                    <M x="\bar\alpha(1) = 0"/> requires another parameterization than noise prediction.</>,
                    ko: <><M x="t = 1"/>에서 나누는 값은 <M x="\sqrt{\bar\alpha(1)} = 0.0066"/>이므로 예측의 오차가 <M x="\hat{\boldsymbol{x}}_0"/>에서 152배로 커진다. 다음 줄에서 작은 값 <M x="\sqrt{\bar\alpha(s)}"/>를 곱하므로 상태는 커지지 않는다. <M x="\bar\alpha(1) = 0"/>인 schedule에는 noise 예측이 아닌 다른 parameterization이 필요하다.</>},
            ]}/>

            <h2>Network</h2>
            <T en={<p>
                The input and the output of <M x="\boldsymbol{\epsilon}_\theta"/> have the same shape. For images the usual network is the U-Net (Ronneberger et al., 2015). A sequence of <PageLink slug="cnn">convolutional layers</PageLink> reduces the resolution, so that the units see a large part of
                the image, and a second sequence restores it. Connections between maps of equal resolution carry the pixel positions past the low-resolution part. The page <PageLink slug="segmentation"/> examines this structure. The network of this page has 24, 48 and 64 maps at the resolutions 28, 14 and 7. Each of its six residual blocks consists of two
                convolutions with group normalization. The time enters as sines and cosines of <M x="1000\,t"/> at 16 frequencies, which are mapped to a vector of length 64 and added to a learned vector of the class. In every block this vector determines a scale and a shift of each map.
            </p>} ko={<p>
                <M x="\boldsymbol{\epsilon}_\theta"/>의 입력과 출력은 크기가 같다. 이미지에는 보통 U-Net을 쓴다(Ronneberger et al., 2015). <PageLink slug="cnn">Convolutional layer</PageLink>들이 해상도를 낮추어 unit이 이미지의 넓은 부분을 보게 하고, 이어지는 layer들이 해상도를
                복원한다. 해상도가 같은 map 사이의 연결은 낮은 해상도를 거치지 않고 pixel의 위치 정보를 전달한다. 이 구조는 <PageLink slug="segmentation"/> 페이지에서 다룬다. 이 페이지의 network에는 해상도 28, 14, 7에 map이 각각 24, 48, 64개 있다. Residual block 여섯 개는 각각 group normalization과 convolution 두 개로 이루어진다. 시각은{" "}
                <M x="1000\,t"/>에 대한 16개 frequency의 sine과 cosine으로 입력하고, 이를 길이 64인 벡터로 바꾸어 class의 학습된 벡터와 더한다. 각 block에서 이 벡터가 map마다 scale과 shift를 정한다.
            </p>}/>

            <h2>Demo</h2>
            <T en={<p>
                The first part uses mixtures of Gaussians in the plane, for which the score is known in closed form. The points represent positions at which a gripper can close around an object. All errors are then due to the sampler. The second part uses the U-Net, trained on the 60,000 MNIST training images scaled to{" "}
                <M x="[-1, 1]"/>. It has 321,537 parameters and was trained for 3,500 steps with batch size 64, Adam and a cosine schedule with the initial learning rate 0.002 (seed 0). Training took 14 minutes on two CPU threads. The weights are stored with 8 bits.
            </p>} ko={<p>
                첫째 부분에서는 score를 닫힌 형태로 알 수 있는 평면 위의 Gaussian mixture를 쓴다. 점은 gripper가 물체를 잡을 수 있는 위치를 나타낸다. 이때 모든 오차는 sampler에서 생긴다. 둘째 부분에서는 <M x="[-1, 1]"/>로 조정한 MNIST 학습 이미지 60,000장으로 학습한 U-Net을 쓴다. 파라미터는
                321,537개이고, batch size 64, Adam, 최대 learning rate가 0.002인 cosine schedule로 3,500 step 동안 학습했다(seed 0). 학습에는 CPU thread 두 개로 14분이 걸렸다. Weight는 8 bit로 저장한다.
            </p>}/>
            <DiffusionLab/>
            <table>
                <caption>{t("Table 2. Energy distance between 1,000 generated points and 1,000 data samples, with the exact score. Two independent sets of data samples have the energy distances 0.011, 0.015 and 0.012 for the three mixtures", "표 2. 정확한 score로 생성한 점 1,000개와 데이터 sample 1,000개 사이의 energy distance. 독립적으로 추출한 두 데이터 sample 사이의 energy distance는 세 mixture에서 0.011, 0.015, 0.012이다")}</caption>
                <thead><tr><th>{t("mixture", "mixture")}</th><th><M x="\eta"/></th>{["5", "10", "20", "50", "100", "200"].map((n) => <th key={n}>{t(`${n} steps`, `${n} step`)}</th>)}</tr></thead>
                <tbody>
                    {[[t("rim of a bowl", "그릇의 테두리"), "0", "0.083", "0.014", "0.008", "0.007", "0.007", "0.006"], [t("rim of a bowl", "그릇의 테두리"), "1", "0.093", "0.015", "0.011", "0.007", "0.003", "0.006"],
                        [t("two handles", "두 손잡이"), "0", "0.052", "0.018", "0.009", "0.004", "0.003", "0.003"], [t("two handles", "두 손잡이"), "1", "0.079", "0.019", "0.009", "0.010", "0.022", "0.008"],
                        [t("three objects", "물체 세 개"), "0", "0.070", "0.015", "0.007", "0.003", "0.002", "0.002"], [t("three objects", "물체 세 개"), "1", "0.100", "0.029", "0.012", "0.009", "0.017", "0.004"],
                    ].map(([k, eta, ...v]) => <tr key={k + eta}><th>{k}</th><th>{eta}</th>{v.map((x, i) => <td key={i}>{x}</td>)}</tr>)}
                </tbody>
            </table>
            <T en={<p>
                With 5 steps the error of both samplers is well above the sampling variation, and it is larger for <M x="\eta = 1"/>. From 20 steps on, the values are of the size that two sets of true samples have. The remaining differences, such as 0.022 for <M x="\eta = 1"/> and 100 steps, are due to the random numbers and
                not to the sampler.
            </p>} ko={<p>
                5 step에서는 두 sampler의 오차가 모두 sampling에 의한 변동보다 뚜렷하게 크고, <M x="\eta = 1"/>에서 더 크다. 20 step 이상에서는 실제 sample 두 묶음 사이의 값과 비슷한 크기이다. <M x="\eta = 1"/>, 100 step의 0.022와 같이 남아 있는 차이는 sampler가 아니라 난수에 의한 것이다.
            </p>}/>
            <table>
                <caption>{t("Table 3. 1,000 digits generated by the U-Net, 100 per class. Accuracy: share that the network of the CNN page assigns to the requested class. Distance: squared Fréchet distance between Gaussians fitted to the ten class scores of this network, for the generated images and for 9,000 test images. For the other 1,000 test images the values are 98.4% and 1.78", "표 3. U-Net으로 class마다 100장씩 생성한 숫자 1,000장. 정확도는 CNN 페이지의 network가 지정한 class로 분류한 비율이다. 거리는 이 network가 출력하는 class score 10개에 Gaussian을 맞추어 구한, 생성한 이미지와 시험 이미지 9,000장 사이의 squared Fréchet distance이다. 나머지 시험 이미지 1,000장에서는 98.4%와 1.78이다")}</caption>
                <thead><tr><th>{t("steps", "step 수")}</th><th><M x="\eta"/></th><th><M x="w"/></th><th>{t("accuracy", "정확도")}</th><th>{t("distance", "거리")}</th></tr></thead>
                <tbody>
                    {[["5", "0", "0", "83.2%", "26.92"], ["5", "1", "0", "96.2%", "23.92"], ["10", "0", "0", "85.3%", "9.54"], ["10", "1", "0", "94.8%", "7.20"], ["20", "0", "0", "85.8%", "5.22"], ["20", "1", "0", "93.3%", "1.83"],
                        ["50", "0", "0", "85.3%", "4.12"], ["50", "1", "0", "91.5%", "1.89"], ["20", "0", "1", "98.7%", "7.70"], ["20", "0", "3", "99.9%", "36.86"], ["20", "0", "6", "99.8%", "63.16"],
                    ].map(([n, eta, w, ...v]) => <tr key={n + eta + w}><th>{n}</th><th>{eta}</th><th>{w}</th>{v.map((x, i) => <td key={i}>{x}</td>)}</tr>)}
                </tbody>
            </table>
            <T en={<p>
                Without guidance the distance decreases with the number of steps. In contrast to Table 2, the stochastic sampler is better at every number of steps, although both have the same marginals for the exact score. The difference is due to the error of the learned score. With <M x="\eta = 1"/> and 20 steps the distance
                is as small as between two sets of test images. The accuracy then is still 5 points lower than for test images. Guidance raises the accuracy, and the distance increases with <M x="w"/>, because the samples concentrate on typical shapes of each class. Heusel et al. (2017) introduced the Fréchet distance with the
                features of a large network. The values here use a small classifier and cannot be compared with published ones.
            </p>} ko={<p>
                Guidance가 없으면 step 수가 늘어날수록 거리가 감소한다. 표 2와 달리 모든 step 수에서 stochastic sampler의 결과가 더 좋다. 정확한 score에서는 두 sampler의 주변분포가 같으므로 이 차이는 학습한 score의 오차에서 생긴다. <M x="\eta = 1"/>, 20 step의 거리는 시험 이미지 두 묶음 사이의 거리만큼 작지만,
                정확도는 시험 이미지보다 5%p 낮다. Guidance를 적용하면 정확도가 높아진다. 그러나 sample이 각 class의 전형적인 모양에 집중되므로 <M x="w"/>가 커지면 거리도 증가한다. Heusel et al.(2017)은 큰 network의 feature로 Fréchet distance를 정의했다. 여기에서는 작은 classifier를 썼으므로 발표된 값과 비교할 수 없다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Cost of sampling.</strong> Every step evaluates the whole network. With few steps the discretization error dominates, as Table 2 shows. <PageLink slug="flow-matching">Flow matching</PageLink> chooses paths that are easier to integrate. Higher-order solvers and other time grids reduce the number of steps further (Karras et al., 2022).</li>
                <li><strong>Resolution of the score.</strong> Where <M x="q_t"/> is small, there are few training examples and the prediction is inaccurate. The large noise levels fill these regions with points, which is a reason to train on all levels.</li>
                <li><strong>Exactness of the marginals.</strong> The equality of the stochastic and the deterministic sampler assumes the exact score. With a learned score the deterministic path retains earlier errors, whereas added noise partly removes them (Table 3). For few steps the noise adds to the discretization error (Table 2).</li>
                <li><strong>Memorization.</strong> The exact minimizer of the loss for a finite training set is the score of the noisy training points, and an exact sampler would reproduce the training examples. New samples result from the limited capacity and the smoothness of the network.</li>
                <li><strong>Likelihood.</strong> The bound or the probability flow ODE give the log-likelihood of a point, but only after many evaluations of the network.</li>
            </ul>} ko={<ul>
                <li><strong>Sampling의 비용.</strong> Step마다 network 전체를 계산한다. Step이 적으면 표 2와 같이 discretization error가 커진다. <PageLink slug="flow-matching">Flow matching</PageLink>은 적분하기 쉬운 경로를 선택한다. 고차 solver와 다른 time grid를 쓰면 step 수를 더 줄일 수 있다(Karras et al., 2022).</li>
                <li><strong>Score의 정확도.</strong> <M x="q_t"/>가 작은 곳에는 학습 example이 적어 예측이 부정확하다. Noise가 큰 단계에서는 이런 영역에도 점이 놓이며, 이것이 모든 단계에서 학습하는 이유 가운데 하나이다.</li>
                <li><strong>주변분포의 일치.</strong> Stochastic sampler와 deterministic sampler의 분포가 같다는 결과는 정확한 score를 가정한다. 학습한 score를 쓰면 deterministic 경로에는 앞에서 생긴 오차가 남는다. Noise를 더하면 이 오차가 일부 제거된다(표 3). 그러나 step이 적으면 discretization error가 더 커진다(표 2).</li>
                <li><strong>Memorization.</strong> 학습 데이터가 유한할 때 loss의 정확한 최소점은 noise를 더한 학습 데이터의 score이며, 정확한 sampler는 학습 example을 그대로 생성한다. 새로운 sample이 나오는 이유는 network의 표현력이 제한되고 함수가 매끄럽기 때문이다.</li>
                <li><strong>Likelihood.</strong> Bound나 probability flow ODE로 한 점의 log-likelihood를 구할 수 있지만, network를 여러 번 계산해야 한다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/generative/diffusion.py", code: python}, {path: "python/ai/generative/unet.py", code: network}, {path: "python/ai/generative/train_unet.py", code: training},
                {path: "document/src/engine/diffusion.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>B. D. O. Anderson, <a href="https://doi.org/10.1016/0304-4149(82)90051-5">Reverse-time diffusion equation models</a>, Stochastic Processes and their Applications, 1982.</li>
                <li>P. Vincent, <a href="https://doi.org/10.1162/NECO_a_00142">A Connection Between Score Matching and Denoising Autoencoders</a>, Neural Computation, 2011.</li>
                <li>J. Sohl-Dickstein, E. A. Weiss, N. Maheswaranathan, S. Ganguli, <a href="https://arxiv.org/abs/1503.03585">Deep Unsupervised Learning using Nonequilibrium Thermodynamics</a>, ICML, 2015.</li>
                <li>O. Ronneberger, P. Fischer, T. Brox, <a href="https://arxiv.org/abs/1505.04597">U-Net: Convolutional Networks for Biomedical Image Segmentation</a>, MICCAI, 2015.</li>
                <li>M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, S. Hochreiter, <a href="https://arxiv.org/abs/1706.08500">GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium</a>, NIPS, 2017.</li>
                <li>J. Ho, A. Jain, P. Abbeel, <a href="https://arxiv.org/abs/2006.11239">Denoising Diffusion Probabilistic Models</a>, NeurIPS, 2020.</li>
                <li>J. Song, C. Meng, S. Ermon, <a href="https://arxiv.org/abs/2010.02502">Denoising Diffusion Implicit Models</a>, 2020.</li>
                <li>Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole, <a href="https://arxiv.org/abs/2011.13456">Score-Based Generative Modeling through Stochastic Differential Equations</a>, ICLR, 2021.</li>
                <li>D. P. Kingma, T. Salimans, B. Poole, J. Ho, <a href="https://arxiv.org/abs/2107.00630">Variational Diffusion Models</a>, NeurIPS, 2021.</li>
                <li>T. Karras, M. Aittala, T. Aila, S. Laine, <a href="https://arxiv.org/abs/2206.00364">Elucidating the Design Space of Diffusion-Based Generative Models</a>, NeurIPS, 2022.</li>
                <li>J. Ho, T. Salimans, <a href="https://arxiv.org/abs/2207.12598">Classifier-Free Diffusion Guidance</a>, 2022.</li>
                <li>A. Bradley, P. Nakkiran, <a href="https://arxiv.org/abs/2408.09000">Classifier-Free Guidance is a Predictor-Corrector</a>, 2024.</li>
            </ul>
        </>
    )
}

export default Diffusion
