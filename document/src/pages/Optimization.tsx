import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import OptimizationLab from "../views/OptimizationLab"
import python from "../../../python/ai/foundations/optimization.py?raw"
import typescript from "../engine/optimization.ts?raw"

const DESCENT = "https://robotics-study.github.io/control_and_optimizatin_basic/algo/descent"

const Optimization = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                Training a network means reducing an objective by many small changes of the parameters, each computed from a gradient. This page treats the rules that turn the
                gradient into a change. It derives the convergence rate of gradient descent and of momentum on a quadratic, the error that remains when the gradient is noisy, and
                the update of Adam with a case in which Adam converges to the worst point. AdamW, learning rate schedules, Muon and the scaling of learning rates
                with the width of a network follow.
            </p>} ko={<p>
                신경망의 학습은 gradient로 계산한 작은 변화를 파라미터에 반복해서 적용하여 목적함수를 줄이는 과정이다. 이 페이지에서는 gradient로부터 파라미터의 변화를 정하는 규칙을 다룬다.
                이차함수에서 gradient descent와 momentum의 수렴 속도를 유도하고, gradient에 noise가 있을 때 남는 오차를 구한다. 이어서 Adam의 update를 유도하고 Adam이 가장 나쁜 점으로 수렴하는
                예를 증명한다. 마지막으로 AdamW, learning rate schedule, Muon, 그리고 신경망의 width에 따라 learning rate를 정하는 방법을 설명한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                The objective <M x="J(\theta) = \frac{1}{N}\sum_{n} L_n(\theta)"/> is the mean loss over <M x="N"/> examples, and <PageLink slug="backpropagation"/> computes its gradient. One exact
                gradient requires a pass over all examples. Stochastic gradient descent (SGD) replaces it by the gradient of the mean loss over a batch of <M x="B"/> examples:
            </p>} ko={<p>
                목적함수 <M x="J(\theta) = \frac{1}{N}\sum_{n} L_n(\theta)"/>는 example <M x="N"/>개에 대한 loss의 평균이고, 그 gradient는 <PageLink slug="backpropagation"/>으로 계산한다. 정확한
                gradient를 한 번 구하려면 모든 example을 처리해야 한다. Stochastic gradient descent(SGD)는 example <M x="B"/>개로 이루어진 batch에서 구한 평균 loss의 gradient를 대신 사용한다.
            </p>}/>
            <Equation x="\theta_{t+1} = \theta_t - \eta\, g_t, \qquad g_t = \frac{1}{B} \sum_{n \in \mathcal{B}_t} \nabla L_n(\theta_t)" terms={[
                ["\\theta_t", t("parameters after t steps, collected in one vector", "t번째 step 이후의 파라미터를 모은 벡터")],
                ["g_t", t("gradient computed from the batch at step t", "step t의 batch에서 구한 gradient")],
                ["\\mathcal{B}_t", t("batch: a uniformly random set of example indices", "batch. 균등하게 무작위로 고른 example 번호의 집합")],
                ["B", t("batch size", "batch size")],
                ["\\eta", t("learning rate, positive", "learning rate. 양수")],
                ["L_n", t("loss of example n", "n번째 example의 loss")],
            ]}/>
            <T en={<p>
                Every example is in the batch with the same probability, so <M x="\mathbb{E}[g_t \mid \theta_t] = \nabla J(\theta_t)"/>: the batch gradient is unbiased. Its
                covariance is proportional to <M x="1/B"/> if the examples are drawn with replacement. In practice the examples are shuffled and divided into
                batches, and one pass over all of them is an epoch. The page answers three questions. How many steps are required, which error remains because of the noise, and
                how are parameters treated whose gradients differ by orders of magnitude?
            </p>} ko={<p>
                모든 example이 같은 확률로 batch에 포함되므로 <M x="\mathbb{E}[g_t \mid \theta_t] = \nabla J(\theta_t)"/>이다. 즉 batch gradient는 unbiased이다. Example을 복원 추출하면
                covariance는 <M x="1/B"/>에 비례한다. 실제로는 example을 섞은 뒤 batch로 나누어 쓰며, 전체를 한 번 사용하는 것을 epoch이라고 한다. 이 페이지에서는 세 가지를 다룬다. 필요한 step의 수,
                noise 때문에 남는 오차, 그리고 gradient의 크기가 서로 크게 다른 파라미터를 처리하는 방법이다.
            </p>}/>

            <h2>Gradient Descent</h2>
            <T en={<p>
                The first result holds for every smooth objective, convex or not. It limits the learning rate by the curvature. The gradient is Lipschitz continuous with
                constant <M x="\Lambda"/> if <M x="\lVert \nabla J(\theta) - \nabla J(\theta') \rVert \le \Lambda \lVert \theta - \theta' \rVert"/> for all <M x="\theta, \theta'"/>. For a twice differentiable
                objective this means that every eigenvalue of the Hessian lies in <M x="[-\Lambda, \Lambda]"/>.
            </p>} ko={<p>
                첫 번째 결과는 convex가 아닌 함수를 포함하여 매끄러운 모든 목적함수에 성립하며, 곡률로 learning rate의 상한을 정한다. 모든 <M x="\theta, \theta'"/>에
                대해 <M x="\lVert \nabla J(\theta) - \nabla J(\theta') \rVert \le \Lambda \lVert \theta - \theta' \rVert"/>이면 gradient가 상수 <M x="\Lambda"/>로 Lipschitz continuous하다고 한다. 두 번 미분
                가능한 목적함수에서는 Hessian의 모든 고윳값이 <M x="[-\Lambda, \Lambda]"/>에 있다는 뜻이다.
            </p>}/>
            <Theorem title={t("decrease in one step", "한 step의 감소량")}>
                <T en={<p>
                    If <M x="\nabla J"/> is Lipschitz continuous with constant <M x="\Lambda"/>, then{" "}
                    <M x="J(\theta - \eta \nabla J(\theta)) \le J(\theta) - \eta\,(1 - \tfrac{\Lambda\eta}{2})\, \lVert \nabla J(\theta) \rVert^2"/>. For{" "}
                    <M x="0 < \eta < 2/\Lambda"/> every step with a nonzero gradient decreases <M x="J"/>.
                </p>} ko={<p>
                    <M x="\nabla J"/>가 상수 <M x="\Lambda"/>로 Lipschitz continuous하면{" "}
                    <M x="J(\theta - \eta \nabla J(\theta)) \le J(\theta) - \eta\,(1 - \tfrac{\Lambda\eta}{2})\, \lVert \nabla J(\theta) \rVert^2"/>이다. 따라서{" "}
                    <M x="0 < \eta < 2/\Lambda"/>이면 gradient가 0이 아닌 모든 step에서 <M x="J"/>가 감소한다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    For a displacement <M x="d"/>, the fundamental theorem of calculus gives{" "}
                    <M x="J(\theta + d) - J(\theta) - \nabla J(\theta)^{\top} d = \int_0^1 (\nabla J(\theta + s d) - \nabla J(\theta))^{\top} d \, ds"/>. By the Cauchy–Schwarz inequality and the Lipschitz condition
                    the integrand is at most <M x="\Lambda s \lVert d \rVert^2"/>, so the integral is at most <M x="\tfrac{\Lambda}{2} \lVert d \rVert^2"/>. Substituting{" "}
                    <M x="d = -\eta \nabla J(\theta)"/> gives <M x="-\eta \lVert \nabla J \rVert^2 + \tfrac{\Lambda \eta^2}{2} \lVert \nabla J \rVert^2"/>.
                </p>} ko={<p>
                    변위 <M x="d"/>에 대해 미적분학의 기본 정리를 적용하면{" "}
                    <M x="J(\theta + d) - J(\theta) - \nabla J(\theta)^{\top} d = \int_0^1 (\nabla J(\theta + s d) - \nabla J(\theta))^{\top} d \, ds"/>이다. Cauchy–Schwarz 부등식과 Lipschitz 조건에 의해
                    피적분함수는 <M x="\Lambda s \lVert d \rVert^2"/> 이하이므로 적분은 <M x="\tfrac{\Lambda}{2} \lVert d \rVert^2"/> 이하이다.{" "}
                    <M x="d = -\eta \nabla J(\theta)"/>를 대입하면 <M x="-\eta \lVert \nabla J \rVert^2 + \tfrac{\Lambda \eta^2}{2} \lVert \nabla J \rVert^2"/>을 얻는다.
                </p>}/>
            </Proof>
            <T en={<p>
                The speed is determined by the ratio of the curvatures. Near a minimum with a positive definite Hessian <M x="H"/>, the objective is approximately the quadratic{" "}
                <M x="J(\theta) = \tfrac{1}{2}(\theta - \theta^*)^{\top} H (\theta - \theta^*)"/>. Let <M x="\mu"/> and <M x="\Lambda"/> be the smallest and the largest eigenvalue of <M x="H"/>, and{" "}
                <M x="\kappa = \Lambda / \mu"/> the condition number.
            </p>} ko={<p>
                수렴 속도는 곡률의 비가 정한다. Hessian <M x="H"/>가 positive definite인 최솟점 근처에서 목적함수는 이차함수{" "}
                <M x="J(\theta) = \tfrac{1}{2}(\theta - \theta^*)^{\top} H (\theta - \theta^*)"/>로 근사된다. <M x="H"/>의 가장 작은 고윳값과 가장 큰 고윳값을 각각 <M x="\mu"/>와 <M x="\Lambda"/>라 하고,
                condition number를 <M x="\kappa = \Lambda / \mu"/>로 정의한다.
            </p>}/>
            <Theorem title={t("rate of gradient descent on a quadratic", "이차함수에서 gradient descent의 수렴 속도")}>
                <T en={<p>
                    On the quadratic, <M x="\lVert \theta_t - \theta^* \rVert \le \rho^t \lVert \theta_0 - \theta^* \rVert"/> with{" "}
                    <M x="\rho = \max(|1 - \eta\mu|, |1 - \eta\Lambda|)"/>. The learning rate <M x="\eta = 2/(\mu + \Lambda)"/> minimizes the rate, and the minimum is{" "}
                    <M x="\rho = (\kappa - 1)/(\kappa + 1)"/>.
                </p>} ko={<p>
                    이 이차함수에서 <M x="\lVert \theta_t - \theta^* \rVert \le \rho^t \lVert \theta_0 - \theta^* \rVert"/>이고{" "}
                    <M x="\rho = \max(|1 - \eta\mu|, |1 - \eta\Lambda|)"/>이다. <M x="\rho"/>는 <M x="\eta = 2/(\mu + \Lambda)"/>에서 최소가 되며, 최솟값은{" "}
                    <M x="(\kappa - 1)/(\kappa + 1)"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The gradient is <M x="H(\theta - \theta^*)"/>, so the error is multiplied by <M x="I - \eta H"/> at every step. In the basis of eigenvectors of <M x="H"/>, the component with
                    eigenvalue <M x="h"/> is multiplied by <M x="1 - \eta h"/>. The function <M x="|1 - \eta h|"/> is convex in <M x="h"/>, so its maximum over <M x="[\mu, \Lambda]"/> is at an end point. As a function
                    of <M x="\eta"/>, <M x="|1 - \eta\mu|"/> decreases until <M x="1/\mu"/>, and <M x="|1 - \eta\Lambda|"/> increases from <M x="1/\Lambda"/>. The maximum of the two is smallest where{" "}
                    <M x="1 - \eta\mu = \eta\Lambda - 1"/>, which is <M x="\eta = 2/(\mu + \Lambda)"/> and gives <M x="(\Lambda - \mu)/(\Lambda + \mu)"/>.
                </p>} ko={<p>
                    Gradient가 <M x="H(\theta - \theta^*)"/>이므로 오차에는 step마다 <M x="I - \eta H"/>가 곱해진다. <M x="H"/>의 고유벡터를 기저로 쓰면 고윳값이 <M x="h"/>인 성분에는{" "}
                    <M x="1 - \eta h"/>가 곱해진다. <M x="|1 - \eta h|"/>는 <M x="h"/>에 대해 convex이므로 <M x="[\mu, \Lambda]"/>에서의 최댓값은 양 끝점 중 하나에 있다. <M x="\eta"/>의 함수로 보면{" "}
                    <M x="|1 - \eta\mu|"/>는 <M x="1/\mu"/>까지 감소하고 <M x="|1 - \eta\Lambda|"/>는 <M x="1/\Lambda"/>부터 증가한다. 두 값 중 큰 값은{" "}
                    <M x="1 - \eta\mu = \eta\Lambda - 1"/>인 곳에서 가장 작다. 이때 <M x="\eta = 2/(\mu + \Lambda)"/>이고 값은 <M x="(\Lambda - \mu)/(\Lambda + \mu)"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                For large <M x="\kappa"/> the rate is approximately <M x="1 - 2/\kappa"/>, so the number of steps grows in proportion to <M x="\kappa"/>. The page{" "}
                <a href={DESCENT}>Gradient Descent and Newton&apos;s Method</a> treats general convex objectives, line search and the use of the exact Hessian. For networks the Hessian is too large to store, and the
                methods below use only gradients.
            </p>} ko={<p>
                <M x="\kappa"/>가 크면 이 값은 약 <M x="1 - 2/\kappa"/>이므로 필요한 step의 수는 <M x="\kappa"/>에 비례한다. 일반적인 convex 목적함수, line search, 정확한 Hessian을 사용하는 방법은{" "}
                <a href={DESCENT}>Gradient Descent and Newton&apos;s Method</a> 페이지에서 다룬다. 신경망의 Hessian은 저장하기에 너무 크므로, 아래의 방법은 gradient만 사용한다.
            </p>}/>

            <h2>Momentum</h2>
            <T en={<p>
                Along a direction of high curvature the gradient changes its sign from step to step, whereas along a direction of low curvature it keeps its sign. A sum over past gradients cancels the former and accumulates the
                latter. This is the heavy-ball method of Polyak (1964), called SGD with momentum when the gradient comes from a batch:
            </p>} ko={<p>
                곡률이 큰 방향에서는 gradient의 부호가 step마다 바뀌고, 곡률이 작은 방향에서는 부호가 유지된다. 과거의 gradient를 더하면 전자는 상쇄되고 후자는 누적된다. 이것이 Polyak(1964)의
                heavy-ball method이며, batch의 gradient를 사용할 때는 SGD with momentum이라고 한다.
            </p>}/>
            <Equation x="m_t = \beta\, m_{t-1} + g_t, \qquad \theta_{t+1} = \theta_t - \eta\, m_t \quad\Longleftrightarrow\quad \theta_{t+1} = \theta_t - \eta\, g_t + \beta\,(\theta_t - \theta_{t-1})" terms={[
                ["m_t", t("new term: accumulated gradient, with initial value 0", "새로 추가된 항. 누적된 gradient. 초깃값은 0")],
                ["\\beta", t("new term: momentum coefficient, 0 ≤ β < 1. For β = 0 the method is SGD", "새로 추가된 항. momentum coefficient. 0 ≤ β < 1이며 β = 0이면 SGD와 같다")],
                ["g_t", t("gradient at step t", "step t의 gradient")],
                ["\\theta_t", t("parameters after t steps", "t번째 step 이후의 파라미터")],
                ["\\eta", t("learning rate", "learning rate")],
            ]}/>
            <T en={<p>
                For a constant gradient <M x="g"/> the sum approaches <M x="g/(1 - \beta)"/>, so the effective learning rate is <M x="\eta/(1 - \beta)"/>, ten times <M x="\eta"/> for{" "}
                <M x="\beta = 0.9"/>.
            </p>} ko={<p>
                Gradient가 일정한 값 <M x="g"/>이면 누적된 값은 <M x="g/(1 - \beta)"/>에 수렴한다. 따라서 실질적인 learning rate는 <M x="\eta/(1 - \beta)"/>이고, <M x="\beta = 0.9"/>이면{" "}
                <M x="\eta"/>의 10배이다.
            </p>}/>
            <Theorem title={t("rate of the heavy-ball method on a quadratic", "이차함수에서 heavy-ball method의 수렴 속도")}>
                <T en={<p>
                    With <M x="\eta = 4/(\sqrt\Lambda + \sqrt\mu)^2"/> and <M x="\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)"/>, the error of the method decreases asymptotically at the rate{" "}
                    <M x="\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)"/>. No constant <M x="\eta, \beta"/> gives a smaller rate for all quadratics with eigenvalues in <M x="[\mu, \Lambda]"/>.
                </p>} ko={<p>
                    <M x="\eta = 4/(\sqrt\Lambda + \sqrt\mu)^2"/>, <M x="\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)"/>이면 오차는 점근적으로{" "}
                    <M x="\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)"/>의 비율로 감소한다. 고윳값이 <M x="[\mu, \Lambda]"/>에 있는 모든 이차함수에서 이보다 작은 비율을 주는 상수 <M x="\eta, \beta"/>는 없다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<>
                    <p>
                        The component <M x="e_t"/> of the error along an eigenvector with eigenvalue <M x="h"/> satisfies <M x="e_{t+1} = (1 + \beta - \eta h)\, e_t - \beta\, e_{t-1}"/>. Its solutions are combinations
                        of <M x="r_1^t"/> and <M x="r_2^t"/>, where <M x="r_1, r_2"/> are the roots of <M x="p(r) = r^2 - (1 + \beta - \eta h)\, r + \beta"/>. The rate is the larger modulus.
                    </p>
                    <p>
                        <strong>The rate is attained.</strong> The roots are complex or equal if <M x="(1 + \beta - \eta h)^2 \le 4\beta"/>, which is the condition{" "}
                        <M x="(1 - \sqrt\beta)^2 \le \eta h \le (1 + \sqrt\beta)^2"/>. Their product is <M x="\beta"/>, so both have modulus <M x="\sqrt\beta"/>. For the stated values,{" "}
                        <M x="1 - \sqrt\beta = 2\sqrt\mu/(\sqrt\Lambda + \sqrt\mu) = \sqrt{\eta\mu}"/> and <M x="1 + \sqrt\beta = 2\sqrt\Lambda/(\sqrt\Lambda + \sqrt\mu) = \sqrt{\eta\Lambda}"/>. Every eigenvalue in{" "}
                        <M x="[\mu, \Lambda]"/> satisfies the condition. At the two end points the roots are equal and the error is of order <M x="t\,\rho^t"/>.
                    </p>
                    <p>
                        <strong>No smaller rate is possible.</strong> Let all roots have modulus at most <M x="r < 1"/> for every <M x="h \in [\mu, \Lambda]"/>. The leading coefficient of <M x="p"/> is positive, so <M x="p(r) \ge 0"/> and{" "}
                        <M x="p(-r) \ge 0"/>. Written out for <M x="h = \mu"/> and <M x="h = \Lambda"/>, these are <M x="\eta\mu\, r \ge (1 - r)(r - \beta)"/> and{" "}
                        <M x="\eta\Lambda\, r \le (1 + r)(r + \beta)"/>. The product of the roots gives <M x="|\beta| \le r^2 < r"/>, so division is allowed:{" "}
                        <M x="\kappa \le \frac{1 + r}{1 - r} \cdot \frac{r + \beta}{r - \beta} \le \Big(\frac{1 + r}{1 - r}\Big)^2"/>. The second inequality holds because the fraction increases with{" "}
                        <M x="\beta"/> and <M x="\beta \le r^2"/>. Solving for <M x="r"/> gives <M x="r \ge (\sqrt\kappa - 1)/(\sqrt\kappa + 1)"/>.
                    </p>
                </>} ko={<>
                    <p>
                        고윳값이 <M x="h"/>인 고유벡터 방향의 오차 성분 <M x="e_t"/>는 <M x="e_{t+1} = (1 + \beta - \eta h)\, e_t - \beta\, e_{t-1}"/>을 만족한다. 해는{" "}
                        <M x="p(r) = r^2 - (1 + \beta - \eta h)\, r + \beta"/>의 두 근 <M x="r_1, r_2"/>에 대한 <M x="r_1^t"/>과 <M x="r_2^t"/>의 결합이다. 수렴 비율은 두 근의 절댓값 중 큰 값이다.
                    </p>
                    <p>
                        <strong>이 비율은 달성된다.</strong> <M x="(1 + \beta - \eta h)^2 \le 4\beta"/>, 즉 <M x="(1 - \sqrt\beta)^2 \le \eta h \le (1 + \sqrt\beta)^2"/>이면 두 근은 켤레복소수이거나 중근이다. 두 근의
                        곱이 <M x="\beta"/>이므로 절댓값은 모두 <M x="\sqrt\beta"/>이다. 정리의 값을 대입하면{" "}
                        <M x="1 - \sqrt\beta = 2\sqrt\mu/(\sqrt\Lambda + \sqrt\mu) = \sqrt{\eta\mu}"/>, <M x="1 + \sqrt\beta = 2\sqrt\Lambda/(\sqrt\Lambda + \sqrt\mu) = \sqrt{\eta\Lambda}"/>이므로{" "}
                        <M x="[\mu, \Lambda]"/>에 있는 모든 고윳값이 조건을 만족한다. 양 끝점에서는 중근이므로 오차의 크기는 <M x="t\,\rho^t"/>의 차수이다.
                    </p>
                    <p>
                        <strong>더 작은 비율은 없다.</strong> 모든 <M x="h \in [\mu, \Lambda]"/>에서 두 근의 절댓값이 <M x="r < 1"/> 이하라고 하자. <M x="p"/>의 최고차항 계수가 양수이므로 <M x="p(r) \ge 0"/>,{" "}
                        <M x="p(-r) \ge 0"/>이다. 이를 각각 <M x="h = \mu"/>와 <M x="h = \Lambda"/>에 대해 쓰면 <M x="\eta\mu\, r \ge (1 - r)(r - \beta)"/>와{" "}
                        <M x="\eta\Lambda\, r \le (1 + r)(r + \beta)"/>이다. 근의 곱에서 <M x="|\beta| \le r^2 < r"/>이므로 두 식을 나눌 수 있고,{" "}
                        <M x="\kappa \le \frac{1 + r}{1 - r} \cdot \frac{r + \beta}{r - \beta} \le \Big(\frac{1 + r}{1 - r}\Big)^2"/>이다. 둘째 부등식은 분수가 <M x="\beta"/>에 대해 증가하고{" "}
                        <M x="\beta \le r^2"/>이기 때문에 성립한다. <M x="r"/>에 대해 풀면 <M x="r \ge (\sqrt\kappa - 1)/(\sqrt\kappa + 1)"/>이다.
                    </p>
                </>}/>
            </Proof>
            <Example title={<M x="\kappa = 9"/>}>
                <T en={<p>
                    Let <M x="J = \tfrac12(\theta_1^2 + 9\,\theta_2^2)"/> and <M x="\theta_0 = (9, 1)"/>, so <M x="J = 45"/>. Gradient descent uses <M x="\eta = 2/(1 + 9) = 0.2"/>, which multiplies{" "}
                    <M x="\theta_1"/> by <M x="0.8"/> and <M x="\theta_2"/> by <M x="-0.8"/>. The heavy-ball method uses <M x="\eta = 4/(3 + 1)^2 = \tfrac14"/> and{" "}
                    <M x="\beta = (\tfrac{3 - 1}{3 + 1})^2 = \tfrac14"/> and has the rate <M x="\tfrac12"/>. Its second step is, for the first component,{" "}
                    <M x="6.75 - \tfrac14 \cdot 6.75 + \tfrac14 (6.75 - 9) = 4.5"/>.
                </p>} ko={<p>
                    <M x="J = \tfrac12(\theta_1^2 + 9\,\theta_2^2)"/>, <M x="\theta_0 = (9, 1)"/>이면 <M x="J = 45"/>이다. Gradient descent에서는 <M x="\eta = 2/(1 + 9) = 0.2"/>이므로 step마다{" "}
                    <M x="\theta_1"/>에 <M x="0.8"/>, <M x="\theta_2"/>에 <M x="-0.8"/>이 곱해진다. Heavy-ball method에서는 <M x="\eta = 4/(3 + 1)^2 = \tfrac14"/>,{" "}
                    <M x="\beta = (\tfrac{3 - 1}{3 + 1})^2 = \tfrac14"/>이고 수렴 비율은 <M x="\tfrac12"/>이다. 예를 들어 첫째 성분의 두 번째 step은{" "}
                    <M x="6.75 - \tfrac14 \cdot 6.75 + \tfrac14 (6.75 - 9) = 4.5"/>이다.
                </p>}/>
                <table>
                    <thead><tr><th><M x="t"/></th>{[0, 1, 2, 3, 4].map((n) => <th key={n}>{n}</th>)}</tr></thead>
                    <tbody>
                        <tr><th>gradient descent</th><td>(9, 1)</td><td>(7.2, −0.8)</td><td>(5.76, 0.64)</td><td>(4.608, −0.512)</td><td>(3.686, 0.410)</td></tr>
                        <tr><th><M x="J"/></th><td>45</td><td>28.8</td><td>18.43</td><td>11.80</td><td>7.55</td></tr>
                        <tr><th>heavy ball</th><td>(9, 1)</td><td>(6.75, −1.25)</td><td>(4.5, 1)</td><td>(2.813, −0.688)</td><td>(1.688, 0.438)</td></tr>
                        <tr><th><M x="J"/></th><td>45</td><td>29.81</td><td>14.63</td><td>6.08</td><td>2.29</td></tr>
                    </tbody>
                </table>
            </Example>
            <table>
                <caption>{t("Table 1. Steps until both parameters are below 10⁻⁶ in absolute value, for eigenvalues 1/κ and 1, start (1, 1) and the optimal constants", "표 1. 두 파라미터의 절댓값이 모두 10⁻⁶보다 작아질 때까지의 step 수. 고윳값은 1/κ과 1, 시작점은 (1, 1)이며 최적 상수를 사용했다")}</caption>
                <thead><tr><th><M x="\kappa"/></th><th><M x="\frac{\kappa - 1}{\kappa + 1}"/></th><th>gradient descent</th><th><M x="\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}"/></th><th>heavy ball</th></tr></thead>
                <tbody>
                    <tr><td>10</td><td>0.818</td><td>69</td><td>0.520</td><td>27</td></tr>
                    <tr><td>100</td><td>0.980</td><td>691</td><td>0.818</td><td>95</td></tr>
                    <tr><td>1000</td><td>0.998</td><td>6908</td><td>0.939</td><td>321</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The steps of gradient descent grow as <M x="\kappa"/> and those of the heavy-ball method as <M x="\sqrt\kappa"/>. The theorem requires the constants of a quadratic. For general convex objectives the heavy-ball
                method with these constants need not converge, and Nesterov&apos;s variant, which evaluates the gradient at the extrapolated point, is used where a guarantee is needed.
            </p>} ko={<p>
                Gradient descent의 step 수는 <M x="\kappa"/>에, heavy-ball method의 step 수는 <M x="\sqrt\kappa"/>에 비례하여 증가한다. 이 정리는 이차함수에 대한 것이다. 일반적인 convex 목적함수에서는 같은 상수를 쓰는
                heavy-ball method가 수렴하지 않을 수 있으며, 보장이 필요하면 외삽한 점에서 gradient를 구하는 Nesterov의 방법을 사용한다.
            </p>}/>

            <h2>{t("Gradient Noise", "Gradient noise")}</h2>
            <T en={<p>
                With batch gradients, the parameters do not converge for a constant learning rate. They fluctuate around the minimum. The model case is one parameter with curvature{" "}
                <M x="h"/> and minimum 0, where <M x="g_t = h\,\theta_t + \xi_t"/> and the noise <M x="\xi_t"/> is independent between steps with mean 0 and variance <M x="\sigma^2"/>.
            </p>} ko={<p>
                Batch gradient를 사용하면서 learning rate를 일정하게 유지하면 파라미터는 수렴하지 않고 최솟점 주위에서 계속 변동한다. 곡률이 <M x="h"/>이고 최솟점이 0인 파라미터 하나를 생각하자.{" "}
                <M x="g_t = h\,\theta_t + \xi_t"/>이고, noise <M x="\xi_t"/>는 step마다 독립이며 평균이 0, 분산이 <M x="\sigma^2"/>이다.
            </p>}/>
            <Theorem title={t("stationary variance", "stationary variance")}>
                <T en={<p>
                    If the iteration without noise converges, the variance of <M x="\theta_t"/> under the heavy-ball method approaches the value below. For <M x="\beta = 0"/> it is{" "}
                    <M x="\eta\sigma^2 / (h(2 - \eta h))"/>.
                </p>} ko={<p>
                    Noise가 없을 때 반복이 수렴하면, heavy-ball method에서 <M x="\theta_t"/>의 분산은 아래 값에 수렴한다. <M x="\beta = 0"/>이면 이 값은{" "}
                    <M x="\eta\sigma^2 / (h(2 - \eta h))"/>이다.
                </p>}/>
                <Equation x="\operatorname{Var}(\theta) = \frac{\eta^2 \sigma^2\, (1 + \beta)}{(1 - \beta)\, \eta h\, \big(2(1 + \beta) - \eta h\big)} \;\approx\; \frac{\eta}{1 - \beta} \cdot \frac{\sigma^2}{2h} \quad (\eta h \ll 1)" terms={[
                    ["\\operatorname{Var}(\\theta)", t("new term: stationary variance of the parameter", "새로 추가된 항. 파라미터의 stationary variance")],
                    ["\\sigma^2", t("new term: variance of the gradient noise, proportional to 1/B", "새로 추가된 항. gradient noise의 분산. 1/B에 비례한다")],
                    ["h", t("new term: curvature of the objective", "새로 추가된 항. 목적함수의 곡률")],
                    ["\\eta", t("learning rate", "learning rate")],
                    ["\\beta", t("momentum coefficient", "momentum coefficient")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The iteration is <M x="\theta_{t+1} = \varphi\,\theta_t - \beta\,\theta_{t-1} - \eta\,\xi_t"/> with <M x="\varphi = 1 + \beta - \eta h"/>. Let <M x="c_0"/> be the stationary variance and{" "}
                    <M x="c_1"/> the covariance of consecutive values. Multiplying the recursion by <M x="\theta_t"/> and taking expectations gives <M x="c_1 = \varphi c_0 - \beta c_1"/>, so{" "}
                    <M x="c_1 = \varphi c_0/(1 + \beta)"/>. Squaring it gives <M x="c_0 = \varphi^2 c_0 + \beta^2 c_0 - 2\varphi\beta c_1 + \eta^2\sigma^2"/>. Substitution of <M x="c_1"/> yields{" "}
                    <M x="c_0\, \tfrac{1 - \beta}{1 + \beta} \big((1 + \beta)^2 - \varphi^2\big) = \eta^2\sigma^2"/>, and <M x="(1 + \beta)^2 - \varphi^2 = \eta h\,(2(1 + \beta) - \eta h)"/>.
                </p>} ko={<p>
                    <M x="\varphi = 1 + \beta - \eta h"/>라 하면 반복식은 <M x="\theta_{t+1} = \varphi\,\theta_t - \beta\,\theta_{t-1} - \eta\,\xi_t"/>이다. Stationary variance를 <M x="c_0"/>, 연속한 두 값의
                    공분산을 <M x="c_1"/>이라 하자. 반복식에 <M x="\theta_t"/>를 곱하고 기댓값을 취하면 <M x="c_1 = \varphi c_0 - \beta c_1"/>이므로 <M x="c_1 = \varphi c_0/(1 + \beta)"/>이다. 반복식을
                    제곱하면 <M x="c_0 = \varphi^2 c_0 + \beta^2 c_0 - 2\varphi\beta c_1 + \eta^2\sigma^2"/>이다. <M x="c_1"/>을 대입하면{" "}
                    <M x="c_0\, \tfrac{1 - \beta}{1 + \beta} \big((1 + \beta)^2 - \varphi^2\big) = \eta^2\sigma^2"/>이고, <M x="(1 + \beta)^2 - \varphi^2 = \eta h\,(2(1 + \beta) - \eta h)"/>이다.
                </p>}/>
            </Proof>
            <T en={<>
                <p>
                    The variance is proportional to the effective learning rate. At equal <M x="\eta/(1 - \beta)"/>, momentum does not reduce the fluctuation. For <M x="h = \sigma = 1"/>, simulations of 200,000 steps gave 0.0529 for{" "}
                    <M x="(\eta, \beta) = (0.1, 0)"/>, 0.0500 for <M x="(0.01, 0.9)"/> and 0.523 for <M x="(0.1, 0.9)"/>. The formula gives 0.0526, 0.0501 and 0.514. The benefit of momentum is the faster decrease along directions of low curvature.
                </p>
                <p>
                    The fluctuation vanishes only if the learning rate decreases. With <M x="\eta_t = 1/(h(t + 1))"/> the recursion becomes{" "}
                    <M x="(t + 1)\,\theta_{t+1} = t\,\theta_t - \xi_t/h"/>. Hence <M x="\theta_T = -\frac{1}{hT}\sum_{t < T} \xi_t"/> and <M x="\mathbb{E}[\theta_T^2] = \sigma^2/(h^2 T)"/>. Robbins and Monro
                    (1951) gave the general conditions <M x="\sum_t \eta_t = \infty"/> and <M x="\sum_t \eta_t^2 < \infty"/>: the steps can reach any distance, and the accumulated noise is finite.
                </p>
            </>} ko={<>
                <p>
                    분산은 실질적인 learning rate에 비례한다. <M x="\eta/(1 - \beta)"/>가 같으면 momentum은 변동을 줄이지 않는다. <M x="h = \sigma = 1"/>에서 200,000 step을 시뮬레이션한 분산은{" "}
                    <M x="(\eta, \beta) = (0.1, 0)"/>에서 0.0529, <M x="(0.01, 0.9)"/>에서 0.0500, <M x="(0.1, 0.9)"/>에서 0.523이다. 식의 값은 각각 0.0526, 0.0501, 0.514이다. Momentum의 이점은 곡률이 작은
                    방향에서 더 빨리 감소하는 데 있다.
                </p>
                <p>
                    변동은 learning rate를 줄여야만 없어진다. <M x="\eta_t = 1/(h(t + 1))"/>이면 반복식은 <M x="(t + 1)\,\theta_{t+1} = t\,\theta_t - \xi_t/h"/>가 된다. 따라서{" "}
                    <M x="\theta_T = -\frac{1}{hT}\sum_{t < T} \xi_t"/>이고 <M x="\mathbb{E}[\theta_T^2] = \sigma^2/(h^2 T)"/>이다. Robbins와 Monro(1951)는 일반적인 조건으로 <M x="\sum_t \eta_t = \infty"/>와{" "}
                    <M x="\sum_t \eta_t^2 < \infty"/>를 제시했다. 첫째 조건에 의해 어떤 거리도 이동할 수 있고, 둘째 조건에 의해 누적되는 noise가 유한하다.
                </p>
            </>}/>

            <h2>Adam</h2>
            <T en={<p>
                A single learning rate must suit the direction of highest curvature. If the gradients of different parameters differ by orders of magnitude, the others change slowly. Adam (Kingma &amp; Ba, 2015) divides
                the averaged gradient of every parameter by an estimate of its own magnitude:
            </p>} ko={<p>
                Learning rate가 하나이면 곡률이 가장 큰 방향에 맞추어야 한다. 파라미터에 따라 gradient의 크기가 크게 다르면 나머지 파라미터는 느리게 변한다. Adam(Kingma &amp; Ba, 2015)은 파라미터마다
                gradient의 평균을 그 파라미터의 gradient 크기에 대한 추정값으로 나눈다.
            </p>}/>
            <Equation x="\begin{aligned} m_t &= \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, & \hat m_t &= \frac{m_t}{1 - \beta_1^t} \\ v_t &= \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2, & \hat v_t &= \frac{v_t}{1 - \beta_2^t} \end{aligned} \qquad \theta_{t} = \theta_{t-1} - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}" terms={[
                ["g_t", t("gradient of the batch at step t = 1, 2, …. All operations are element-wise", "step t = 1, 2, …에서 batch의 gradient. 모든 연산은 원소별로 한다")],
                ["m_t, v_t", t("new terms: moving averages of the gradient and of its square, initialized to 0", "새로 추가된 항. gradient와 그 제곱의 moving average. 초깃값은 0")],
                ["\\beta_1, \\beta_2", t("decay rates, usually 0.9 and 0.999", "감쇠율. 보통 0.9와 0.999")],
                ["\\hat m_t, \\hat v_t", t("new terms: bias-corrected averages", "새로 추가된 항. bias를 보정한 평균")],
                ["\\theta_t", t("parameters after step t", "step t 이후의 파라미터")],
                ["\\eta", t("learning rate", "learning rate")],
                ["\\epsilon", t("small constant that prevents division by zero, usually 10⁻⁸", "0으로 나누는 것을 막는 작은 상수. 보통 10⁻⁸")],
            ]}/>
            <Theorem title="bias correction">
                <T en={<p>
                    If <M x="\mathbb{E}[g_i]"/> and <M x="\mathbb{E}[g_i^2]"/> do not depend on <M x="i"/>, then <M x="\mathbb{E}[\hat m_t] = \mathbb{E}[g]"/> and{" "}
                    <M x="\mathbb{E}[\hat v_t] = \mathbb{E}[g^2]"/> for every <M x="t \ge 1"/>.
                </p>} ko={<p>
                    <M x="\mathbb{E}[g_i]"/>와 <M x="\mathbb{E}[g_i^2]"/>이 <M x="i"/>에 의존하지 않으면, 모든 <M x="t \ge 1"/>에서 <M x="\mathbb{E}[\hat m_t] = \mathbb{E}[g]"/>이고{" "}
                    <M x="\mathbb{E}[\hat v_t] = \mathbb{E}[g^2]"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Unrolling the recursion from <M x="m_0 = 0"/> gives <M x="m_t = (1 - \beta_1)\sum_{i=1}^{t} \beta_1^{t-i} g_i"/>. The weights sum to{" "}
                    <M x="(1 - \beta_1)\frac{1 - \beta_1^t}{1 - \beta_1} = 1 - \beta_1^t"/>, so <M x="\mathbb{E}[m_t] = (1 - \beta_1^t)\,\mathbb{E}[g]"/>. The same calculation applies to <M x="v_t"/>.
                </p>} ko={<p>
                    <M x="m_0 = 0"/>에서 점화식을 펼치면 <M x="m_t = (1 - \beta_1)\sum_{i=1}^{t} \beta_1^{t-i} g_i"/>이다. 계수의 합은{" "}
                    <M x="(1 - \beta_1)\frac{1 - \beta_1^t}{1 - \beta_1} = 1 - \beta_1^t"/>이므로 <M x="\mathbb{E}[m_t] = (1 - \beta_1^t)\,\mathbb{E}[g]"/>이다. <M x="v_t"/>에도 같은 계산이 성립한다.
                </p>}/>
            </Proof>
            <T en={<p>
                Without the correction, the first step would be <M x="\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = 0.1/\sqrt{0.001} \approx 3.2"/> times as large. With it, <M x="\hat m_1 = g_1"/> and{" "}
                <M x="\hat v_1 = g_1^2"/>, so every parameter with a nonzero gradient changes by approximately <M x="\eta"/>. Multiplying the loss by a positive constant leaves every step unchanged up to{" "}
                <M x="\epsilon"/>, whereas an SGD step is multiplied by the constant.
            </p>} ko={<p>
                보정하지 않으면 첫 step의 크기는 <M x="\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = 0.1/\sqrt{0.001} \approx 3.2"/>배가 된다. 보정하면 <M x="\hat m_1 = g_1"/>,{" "}
                <M x="\hat v_1 = g_1^2"/>이므로 gradient가 0이 아닌 모든 파라미터가 약 <M x="\eta"/>만큼 변한다. Loss에 양의 상수를 곱하면 SGD의 step에는 그 상수가 곱해지지만, Adam의 step은{" "}
                <M x="\epsilon"/>의 영향을 제외하면 변하지 않는다.
            </p>}/>
            <Example title={t("three steps of Adam", "Adam의 세 step")}>
                <T en={<p>
                    Let <M x="\theta_0 = (1, 1)"/>, <M x="\eta = 0.1"/>, and let the gradients be <M x="(1, 0.01)"/>, <M x="(1, 0.01)"/>, <M x="(-1, 0.01)"/>. In the first two steps{" "}
                    <M x="\hat m = g"/> and <M x="\sqrt{\hat v} = |g|"/>, so both parameters decrease by 0.1 to <M x="(0.8, 0.8)"/>, although the gradients differ by a factor of 100. At the third step, the first component has{" "}
                    <M x="m_3 = 0.1\,(0.81 + 0.9 - 1) = 0.071"/>, <M x="\hat m_3 = 0.071/0.271 = 0.262"/> and <M x="\hat v_3 = 1"/>. The result is <M x="\theta_3 = (0.774, 0.700)"/>. The parameter whose gradient changes its sign
                    receives a smaller step.
                </p>} ko={<p>
                    <M x="\theta_0 = (1, 1)"/>, <M x="\eta = 0.1"/>이고 gradient가 차례로 <M x="(1, 0.01)"/>, <M x="(1, 0.01)"/>, <M x="(-1, 0.01)"/>이라 하자. 처음 두 step에서는{" "}
                    <M x="\hat m = g"/>, <M x="\sqrt{\hat v} = |g|"/>이다. 두 gradient의 크기가 100배 다르지만 두 파라미터 모두 step마다 0.1씩 감소하여 <M x="(0.8, 0.8)"/>이 된다. 세 번째 step에서 첫째 성분은{" "}
                    <M x="m_3 = 0.1\,(0.81 + 0.9 - 1) = 0.071"/>, <M x="\hat m_3 = 0.071/0.271 = 0.262"/>, <M x="\hat v_3 = 1"/>이다. 결과는 <M x="\theta_3 = (0.774, 0.700)"/>이다. Gradient의 부호가 바뀐
                    파라미터는 더 작게 변한다.
                </p>}/>
            </Example>

            <h2>{t("Non-Convergence of Adam", "Adam이 수렴하지 않는 예")}</h2>
            <T en={<p>
                A step divided by <M x="\sqrt{v_t}"/> is small when the gradient is large. If large gradients are rare but informative, this reverses the direction of progress. Reddi et al. (2018) constructed the following
                example. The setting is online: at step <M x="t"/> a loss <M x="f_t"/> is revealed, and the goal is a small mean loss compared with the best fixed <M x="x"/>.
            </p>} ko={<p>
                <M x="\sqrt{v_t}"/>로 나누면 gradient가 클 때 step이 상대적으로 작아진다. 큰 gradient가 드물지만 중요한 정보를 담고 있으면 진행 방향이 반대로 될 수 있다. 다음은 Reddi et al.(2018)의 예이다. Step{" "}
                <M x="t"/>마다 loss <M x="f_t"/>가 주어지며, 목표는 하나로 고정한 최선의 <M x="x"/>에 비해 평균 loss를 작게 하는 것이다.
            </p>}/>
            <Theorem title="Reddi et al., 2018">
                <T en={<p>
                    Let <M x="x \in [-1, 1]"/>, <M x="C > 2"/>, and let <M x="f_t(x) = Cx"/> for <M x="t \equiv 1 \pmod 3"/> and <M x="f_t(x) = -x"/> otherwise. The best fixed point is{" "}
                    <M x="x = -1"/>. Adam without bias correction and with <M x="\beta_1 = 0"/>, <M x="\beta_2 = 1/(1 + C^2)"/>, <M x="\epsilon = 0"/>, any constant <M x="\eta > 0"/> and projection to{" "}
                    <M x="[-1, 1]"/> reaches <M x="x = 1"/>, the worst point, and returns to it after every period of three steps.
                </p>} ko={<p>
                    <M x="x \in [-1, 1]"/>, <M x="C > 2"/>라 하고, <M x="t \equiv 1 \pmod 3"/>이면 <M x="f_t(x) = Cx"/>, 나머지 step에서는 <M x="f_t(x) = -x"/>라 하자. 고정한 점 가운데 최선은{" "}
                    <M x="x = -1"/>이다. Bias correction이 없고 <M x="\beta_1 = 0"/>, <M x="\beta_2 = 1/(1 + C^2)"/>, <M x="\epsilon = 0"/>이며 <M x="\eta > 0"/>이 일정한 Adam에{" "}
                    <M x="[-1, 1]"/>로의 projection을 적용하면, 가장 나쁜 점인 <M x="x = 1"/>에 도달하고 세 step의 주기가 끝날 때마다 이 점으로 돌아온다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<>
                    <p>
                        The sum of the losses over a period is <M x="(C - 2)x"/>, which is smallest at <M x="-1"/>. All gradients are at most <M x="C"/> in absolute value, so <M x="v_t \le C^2"/>. Write{" "}
                        <M x="s = \sqrt{1 + C^2}/C"/>. At the step with gradient <M x="C"/>, <M x="v \ge (1 - \beta_2) C^2 = C^4/(1 + C^2)"/>, so <M x="x"/> decreases by at most <M x="\eta C/\sqrt v \le \eta s"/>.
                    </p>
                    <p>
                        At the following two steps the gradient is <M x="-1"/>. The averages are at most <M x="\beta_2 C^2 + (1 - \beta_2) = \frac{2C^2}{1 + C^2}"/> and{" "}
                        <M x="\beta_2 \frac{2C^2}{1 + C^2} + (1 - \beta_2) = \frac{C^2 (C^2 + 3)}{(1 + C^2)^2}"/>. Before projection, <M x="x"/> therefore increases by at least <M x="\eta s/\sqrt2"/> and{" "}
                        <M x="\eta s \sqrt{(1 + C^2)/(C^2 + 3)}"/>.
                    </p>
                    <p>
                        The net change in a period is at least <M x="\eta s \big(\tfrac{1}{\sqrt 2} + \sqrt{\tfrac{1 + C^2}{C^2 + 3}} - 1\big)"/>. The bracket increases with <M x="C"/> and is 0.552 at <M x="C = 2"/>, and{" "}
                        <M x="s > 1"/>, so the change exceeds <M x="0.55\,\eta"/>. The iterate reaches the boundary <M x="x = 1"/> after finitely many periods. From there the decrease of at most <M x="\eta s"/> is
                        recovered within the same period.
                    </p>
                </>} ko={<>
                    <p>
                        한 주기의 loss를 더하면 <M x="(C - 2)x"/>이고 <M x="-1"/>에서 최소이다. 모든 gradient의 절댓값이 <M x="C"/> 이하이므로 <M x="v_t \le C^2"/>이다.{" "}
                        <M x="s = \sqrt{1 + C^2}/C"/>라 하자. Gradient가 <M x="C"/>인 step에서 <M x="v \ge (1 - \beta_2) C^2 = C^4/(1 + C^2)"/>이므로 <M x="x"/>의 감소량은{" "}
                        <M x="\eta C/\sqrt v \le \eta s"/> 이하이다.
                    </p>
                    <p>
                        이어지는 두 step의 gradient는 <M x="-1"/>이다. 이때 <M x="v"/>는 각각 <M x="\beta_2 C^2 + (1 - \beta_2) = \frac{2C^2}{1 + C^2}"/>과{" "}
                        <M x="\beta_2 \frac{2C^2}{1 + C^2} + (1 - \beta_2) = \frac{C^2 (C^2 + 3)}{(1 + C^2)^2}"/> 이하이다. 따라서 projection 이전의 증가량은 각각 <M x="\eta s/\sqrt2"/>와{" "}
                        <M x="\eta s \sqrt{(1 + C^2)/(C^2 + 3)}"/> 이상이다.
                    </p>
                    <p>
                        한 주기의 변화량은 <M x="\eta s \big(\tfrac{1}{\sqrt 2} + \sqrt{\tfrac{1 + C^2}{C^2 + 3}} - 1\big)"/> 이상이다. 괄호 안의 값은 <M x="C"/>에 대해 증가하고 <M x="C = 2"/>에서 0.552이며{" "}
                        <M x="s > 1"/>이므로, 변화량은 <M x="0.55\,\eta"/>보다 크다. 따라서 유한한 수의 주기 안에 경계 <M x="x = 1"/>에 도달한다. 그 이후에는 한 주기 안에서 <M x="\eta s"/> 이하로 감소한 뒤 다시{" "}
                        <M x="x = 1"/>로 돌아온다.
                    </p>
                </>}/>
            </Proof>
            <T en={<p>
                The paper also proves that for every constant <M x="\beta_1 < \sqrt{\beta_2}"/> some problem of this kind has the same defect. AMSGrad divides by the largest average so far,{" "}
                <M x="\hat v_t = \max(\hat v_{t-1}, v_t)"/>. In the example, the divisor then never decreases, so the two increases of a period together are at most <M x="2\eta/\sqrt{\hat v}"/> while the decrease is{" "}
                <M x="C\eta/\sqrt{\hat v}"/>, and <M x="x"/> moves to <M x="-1"/>.
            </p>} ko={<p>
                이 논문은 <M x="\beta_1 < \sqrt{\beta_2}"/>인 모든 상수에 대해 같은 결함이 나타나는 문제가 있음도 증명했다. AMSGrad는 지금까지의 가장 큰 평균{" "}
                <M x="\hat v_t = \max(\hat v_{t-1}, v_t)"/>로 나눈다. 이 예에서는 나누는 값이 감소하지 않으므로, 한 주기의 감소량이 <M x="C\eta/\sqrt{\hat v}"/>일 때 두 증가량의 합은{" "}
                <M x="2\eta/\sqrt{\hat v}"/> 이하이다. 따라서 <M x="x"/>는 <M x="-1"/>로 이동한다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Mean of the last 300 of 30,000 iterates for C = 3, η = 0.01, β₁ = 0, with bias correction. The optimum is −1", "표 2. C = 3, η = 0.01, β₁ = 0에서 bias correction을 적용한 30,000 step 중 마지막 300 step의 평균. 최적점은 −1이다")}</caption>
                <thead><tr><th><M x="\beta_2"/></th><th>0.1</th><th>0.5</th><th>0.9</th><th>0.99</th><th>0.999</th></tr></thead>
                <tbody>
                    <tr><th>Adam</th><td>0.996</td><td>−0.994</td><td>−0.995</td><td>−0.995</td><td>−0.995</td></tr>
                    <tr><th>AMSGrad</th><td>−0.997</td><td>−0.996</td><td>−0.995</td><td>−0.995</td><td>−0.995</td></tr>
                </tbody>
            </table>
            <T en={<p>
                For this fixed problem a larger <M x="\beta_2"/> removes the failure, because the average then extends over many periods. The rarer the informative gradient, the larger <M x="\beta_2"/> must be. This is one
                reason for the usual value 0.999. AMSGrad has a guarantee in the convex online setting, but Adam and AdamW remain the more common choice for networks.
            </p>} ko={<p>
                문제를 고정하면 <M x="\beta_2"/>를 크게 하여 이 실패를 없앨 수 있다. 평균이 여러 주기에 걸쳐 계산되기 때문이다. 중요한 gradient가 드물게 나타날수록 더 큰 <M x="\beta_2"/>가 필요하며, 이것이 보통 0.999를
                사용하는 이유 중 하나이다. AMSGrad는 convex인 online 문제에서 수렴이 보장되지만, 신경망에는 Adam과 AdamW가 더 널리 쓰인다.
            </p>}/>

            <h2>{t("Weight Decay and AdamW", "Weight decay와 AdamW")}</h2>
            <T en={<p>
                Adding the penalty <M x="\tfrac{\lambda}{2}\lVert\theta\rVert^2"/> to the objective adds <M x="\lambda\theta"/> to the gradient. For SGD the step becomes{" "}
                <M x="(1 - \eta\lambda)\,\theta - \eta g"/>, so the penalty multiplies every weight by the same factor. In Adam, the added gradient is divided by <M x="\sqrt{\hat v_t}"/> as well. Weights with large gradients
                are then reduced less than others. AdamW (Loshchilov &amp; Hutter, 2019) keeps the two operations separate:
            </p>} ko={<p>
                목적함수에 penalty <M x="\tfrac{\lambda}{2}\lVert\theta\rVert^2"/>을 더하면 gradient에 <M x="\lambda\theta"/>가 더해진다. SGD의 step은{" "}
                <M x="(1 - \eta\lambda)\,\theta - \eta g"/>가 되므로, penalty는 모든 weight에 같은 비율을 곱하는 것과 같다. Adam에서는 더해진 gradient도 <M x="\sqrt{\hat v_t}"/>로 나누어지므로, gradient가 큰 weight는 다른
                weight보다 적게 줄어든다. AdamW(Loshchilov &amp; Hutter, 2019)는 두 연산을 분리한다.
            </p>}/>
            <Equation x="\theta_{t} = (1 - \eta\lambda)\,\theta_{t-1} - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}" terms={[
                ["\\lambda", t("new term: weight decay coefficient. The averages contain only the gradient of the loss", "새로 추가된 항. weight decay 계수. 두 평균은 loss의 gradient로만 구한다")],
                ["\\hat m_t, \\hat v_t", t("bias-corrected averages of the gradient and of its square", "bias를 보정한, gradient와 그 제곱의 평균")],
                ["\\eta", t("learning rate", "learning rate")],
                ["\\theta_t", t("parameters after step t", "step t 이후의 파라미터")],
                ["\\epsilon", t("small positive constant", "작은 양의 상수")],
            ]}/>
            <T en={<p>
                The statistical meaning of the penalty is derived on the page <PageLink slug="generalization"/>.
            </p>} ko={<p>
                이 penalty의 통계적 의미는 <PageLink slug="generalization"/> 페이지에서 유도한다.
            </p>}/>

            <h2>{t("Learning Rate Schedules", "Learning rate schedule")}</h2>
            <T en={<p>
                A large learning rate is useful at the beginning, because the distance to the minimum dominates the error. At the end the stationary variance dominates, which is proportional to the learning rate. A schedule multiplies{" "}
                <M x="\eta"/> by a factor that depends on the step. A common choice is a linear warmup followed by a cosine (Goyal et al., 2017; Loshchilov &amp; Hutter, 2017):
            </p>} ko={<p>
                학습 초기에는 최솟점까지의 거리가 오차의 대부분이므로 큰 learning rate가 유리하다. 후반에는 learning rate에 비례하는 stationary variance가 오차의 대부분이 된다. Schedule은 step에 따라 정해지는 비율을{" "}
                <M x="\eta"/>에 곱한다. Linear warmup 다음에 cosine을 사용하는 방법이 널리 쓰인다(Goyal et al., 2017; Loshchilov &amp; Hutter, 2017).
            </p>}/>
            <Equation x="\eta_t = \eta \cdot \begin{cases} (t + 1)/T_w & t < T_w \\[2pt] \tfrac12\Big(1 + \cos\big(\pi\, \tfrac{t - T_w}{T - T_w}\big)\Big) & T_w \le t < T \end{cases}" terms={[
                ["\\eta_t", t("new term: learning rate at step t = 0, …, T − 1", "새로 추가된 항. step t = 0, …, T − 1의 learning rate")],
                ["\\eta", t("largest learning rate", "가장 큰 learning rate")],
                ["T_w", t("new term: number of warmup steps", "새로 추가된 항. warmup step의 수")],
                ["T", t("total number of steps", "전체 step의 수")],
            ]}/>
            <T en={<p>
                Warmup avoids large steps while the curvature is still high and the averages of Adam rest on few gradients. The number of steps must be fixed in advance, since the factor reaches 0 only at <M x="T"/>.
            </p>} ko={<p>
                Warmup은 곡률이 아직 크고 Adam의 평균이 적은 수의 gradient에 의존하는 동안 큰 step을 피하기 위한 것이다. 비율이 <M x="T"/>에서 0이 되므로 전체 step 수를 미리 정해야 한다.
            </p>}/>

            <h2>Muon</h2>
            <T en={<p>
                Adam treats a weight matrix as a list of unrelated numbers. Muon (Jordan et al., 2024) treats it as a linear map. A step that changes the matrix by <M x="O"/> changes the output of the layer by <M x="Ox"/>, whose
                norm is at most <M x="\lVert O \rVert_2 \lVert x \rVert"/>. The spectral norm therefore measures the size of a step, and the following result gives the best step of a given size.
            </p>} ko={<p>
                Adam은 weight 행렬을 서로 관계없는 수의 목록으로 다룬다. Muon(Jordan et al., 2024)은 이를 선형 변환으로 다룬다. 행렬이 <M x="O"/>만큼 변하면 layer의 출력은 <M x="Ox"/>만큼 변하고, 그 norm은{" "}
                <M x="\lVert O \rVert_2 \lVert x \rVert"/> 이하이다. 따라서 spectral norm을 step의 크기로 삼을 수 있다. 다음 정리는 크기가 정해졌을 때 loss를 가장 많이 줄이는 step을 준다.
            </p>}/>
            <Theorem title={t("steepest descent under the spectral norm, Bernstein & Newhouse, 2024", "spectral norm에서의 steepest descent, Bernstein & Newhouse, 2024")}>
                <T en={<p>
                    Let <M x="G = \sum_i s_i u_i v_i^{\top} = U S V^{\top}"/> be a reduced singular value decomposition with <M x="s_i > 0"/>. Among all matrices with <M x="\lVert O \rVert_2 \le 1"/>, the inner product{" "}
                    <M x="\langle G, O \rangle = \sum_{ij} G_{ij} O_{ij}"/> is largest for <M x="O = U V^{\top}"/>, and the maximum is <M x="\sum_i s_i"/>.
                </p>} ko={<p>
                    <M x="G = \sum_i s_i u_i v_i^{\top} = U S V^{\top}"/>를 <M x="s_i > 0"/>인 reduced singular value decomposition이라 하자. <M x="\lVert O \rVert_2 \le 1"/>인 모든 행렬 가운데 내적{" "}
                    <M x="\langle G, O \rangle = \sum_{ij} G_{ij} O_{ij}"/>는 <M x="O = U V^{\top}"/>에서 최대이고, 최댓값은 <M x="\sum_i s_i"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    <M x="\langle G, O \rangle = \sum_i s_i\, u_i^{\top} O v_i \le \sum_i s_i \lVert u_i \rVert \lVert O \rVert_2 \lVert v_i \rVert \le \sum_i s_i"/>. For <M x="O = UV^{\top}"/>, <M x="u_i^{\top} O v_i = 1"/> for
                    every <M x="i"/>, and its singular values are all 1, so it is admissible.
                </p>} ko={<p>
                    <M x="\langle G, O \rangle = \sum_i s_i\, u_i^{\top} O v_i \le \sum_i s_i \lVert u_i \rVert \lVert O \rVert_2 \lVert v_i \rVert \le \sum_i s_i"/>이다. <M x="O = UV^{\top}"/>이면 모든{" "}
                    <M x="i"/>에서 <M x="u_i^{\top} O v_i = 1"/>이고, 모든 singular value가 1이므로 제약을 만족한다.
                </p>}/>
            </Proof>
            <T en={<p>
                All directions of the gradient thus receive the same weight, including those with small singular values. Muon applies this to the accumulated gradient. It replaces the decomposition by a polynomial iteration, which uses only matrix products:
            </p>} ko={<p>
                즉 singular value가 작은 방향을 포함하여 gradient의 모든 방향이 같은 크기로 반영된다. Muon은 누적된 gradient에 이를 적용하며, decomposition 대신 행렬곱만 사용하는 다항식 반복을 쓴다.
            </p>}/>
            <Equation x="\begin{gathered} M_t = \beta M_{t-1} + G_t, \qquad X_0 = \frac{\beta M_t + G_t}{\lVert \beta M_t + G_t \rVert_F} \\ X_{k+1} = a X_k + b\,(X_k X_k^{\top}) X_k + c\,(X_k X_k^{\top})^2 X_k \\ W_{t} = (1 - \eta\lambda)\, W_{t-1} - \eta\, \alpha\, X_5 \end{gathered}" terms={[
                ["W_t", t("weight matrix of a hidden layer after step t", "step t 이후 hidden layer의 weight 행렬")],
                ["G_t, M_t", t("new terms: gradient of W and the accumulated gradient", "새로 추가된 항. W의 gradient와 누적된 gradient")],
                ["X_k", t("new term: iterate that approaches U Vᵀ", "새로 추가된 항. U Vᵀ에 가까워지는 행렬")],
                ["a, b, c", t("3.4445, −4.7750 and 2.0315", "3.4445, −4.7750, 2.0315")],
                ["\\alpha", t("scale of the step, 0.2 √max(rows, columns) in Liu et al. (2025), so that its entries are comparable to a step of Adam", "step의 배율. Liu et al.(2025)에서는 0.2 √max(행의 수, 열의 수)이며, 원소의 크기를 Adam의 step과 비슷하게 한다")],
                ["\\beta", t("momentum coefficient", "momentum coefficient")],
                ["\\eta, \\lambda", t("learning rate and weight decay coefficient", "learning rate와 weight decay 계수")],
            ]}/>
            <T en={<p>
                Substituting <M x="X = U S V^{\top}"/> shows that the iteration keeps <M x="U"/> and <M x="V"/> and maps every singular value to <M x="as + bs^3 + cs^5"/>. The coefficients are chosen for speed and not for convergence to 1.
                After five iterations, initial singular values between 0.01 and 1 lie between 0.68 and 1.14. A value of 0.001 only reaches 0.47.
            </p>} ko={<p>
                <M x="X = U S V^{\top}"/>를 대입하면 이 반복은 <M x="U"/>와 <M x="V"/>를 유지하고 각 singular value를 <M x="as + bs^3 + cs^5"/>로 바꾼다는 것을 알 수 있다. 계수는 1로 수렴하는 것보다 빠르게 커지는 것을
                기준으로 정했다. 다섯 번 반복하면 0.01과 1 사이의 singular value는 0.68과 1.14 사이의 값이 된다. 0.001은 0.47까지만 커진다.
            </p>}/>
            <Example title={t("orthogonalization of a 2 × 2 gradient", "2 × 2 gradient의 orthogonalization")}>
                <T en={<p>
                    For <M x="G = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}"/>, <M x="GG^{\top}"/> has trace 50 and determinant 225. Its eigenvalues are 45 and 5, so the singular values are <M x="3\sqrt5"/> and{" "}
                    <M x="\sqrt5"/>. The orthogonal factor is <M x="UV^{\top} = \tfrac{1}{\sqrt5}\begin{bmatrix} 2 & -1 \\ 1 & 2 \end{bmatrix} \approx \begin{bmatrix} 0.894 & -0.447 \\ 0.447 & 0.894 \end{bmatrix}"/>, and{" "}
                    <M x="\langle G, UV^{\top}\rangle = (6 + 4 + 10)/\sqrt5 = 4\sqrt5"/>, the sum of the singular values. Five iterations give{" "}
                    <M x="\begin{bmatrix} 0.929 & -0.592 \\ 0.252 & 0.759 \end{bmatrix}"/> with singular values 1.134 and 0.753.
                </p>} ko={<p>
                    <M x="G = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}"/>이면 <M x="GG^{\top}"/>의 trace는 50, determinant는 225이다. 고윳값이 45와 5이므로 singular value는 <M x="3\sqrt5"/>와{" "}
                    <M x="\sqrt5"/>이다. 직교 행렬은 <M x="UV^{\top} = \tfrac{1}{\sqrt5}\begin{bmatrix} 2 & -1 \\ 1 & 2 \end{bmatrix} \approx \begin{bmatrix} 0.894 & -0.447 \\ 0.447 & 0.894 \end{bmatrix}"/>이고,{" "}
                    <M x="\langle G, UV^{\top}\rangle = (6 + 4 + 10)/\sqrt5 = 4\sqrt5"/>로 singular value의 합과 같다. 다섯 번 반복한 결과는{" "}
                    <M x="\begin{bmatrix} 0.929 & -0.592 \\ 0.252 & 0.759 \end{bmatrix}"/>이며 singular value는 1.134와 0.753이다.
                </p>}/>
            </Example>
            <T en={<p>
                Muon applies to the weight matrices of hidden layers. Input and output layers, bias and normalization parameters are updated by AdamW.
            </p>} ko={<p>
                Muon은 hidden layer의 weight 행렬에만 적용한다. 입력 layer와 출력 layer, bias, normalization의 파라미터는 AdamW로 update한다.
            </p>}/>

            <h2>{t("Learning Rate and Width", "Width에 따른 learning rate")}</h2>
            <T en={<p>
                A learning rate that is optimal for a small network can be too large for a wider one. The cause is visible in the smallest case, <M x="f = V^{\top} U x"/> with a scalar input <M x="x = 1"/> and vectors{" "}
                <M x="U, V \in \mathbb{R}^n"/>. For the loss <M x="\tfrac12 (y - f)^2"/> and the residual <M x="r = y - f"/>, one step of SGD changes <M x="U"/> by <M x="\eta_U r V"/> and <M x="V"/> by{" "}
                <M x="\eta_V r U"/>. The new output is
            </p>} ko={<p>
                작은 신경망에서 최적인 learning rate가 더 넓은 신경망에서는 너무 클 수 있다. 원인은 가장 작은 예인 <M x="f = V^{\top} U x"/>에서 확인할 수 있다. 입력은 스칼라 <M x="x = 1"/>이고{" "}
                <M x="U, V \in \mathbb{R}^n"/>이다. Loss가 <M x="\tfrac12 (y - f)^2"/>이고 잔차가 <M x="r = y - f"/>이면, SGD의 한 step에서 <M x="U"/>는 <M x="\eta_U r V"/>만큼, <M x="V"/>는{" "}
                <M x="\eta_V r U"/>만큼 변한다. 새로운 출력은 다음과 같다.
            </p>}/>
            <Equation x="f' = V^{\top}U + r\,\big(\eta_V \lVert U \rVert^2 + \eta_U \lVert V \rVert^2\big) + \eta_U \eta_V\, r^2\, U^{\top} V" terms={[
                ["f'", t("new term: output after one step", "새로 추가된 항. 한 step 이후의 출력")],
                ["U, V", t("input and output weights of n linear hidden units", "linear hidden unit n개의 입력 weight와 출력 weight")],
                ["r", t("residual before the step", "step 이전의 잔차")],
                ["\\eta_U, \\eta_V", t("learning rates of the two layers", "두 layer의 learning rate")],
            ]}/>
            <T en={<p>
                In the standard parametrization <M x="\operatorname{Var}(U_i) = 1"/>, <M x="\operatorname{Var}(V_i) = 1/n"/> and both learning rates equal <M x="\eta"/>. Then <M x="\lVert U \rVert^2 \approx n"/>, and the
                output after one step grows as <M x="\eta r n"/>. The maximal update parametrization (muP) of Yang et al. (2022) uses <M x="\operatorname{Var}(V_i) = 1/n^2"/>,{" "}
                <M x="\eta_V = \eta/n"/> and <M x="\eta_U = \eta n"/>. Now <M x="\eta_V\lVert U \rVert^2 \to \eta"/> and <M x="\eta_U\lVert V \rVert^2 \to \eta"/>, while <M x="V^{\top}U"/> has variance{" "}
                <M x="1/n"/>. The output approaches <M x="2\eta y"/> for every large width, and both layers contribute.
            </p>} ko={<p>
                표준적인 방법에서는 <M x="\operatorname{Var}(U_i) = 1"/>, <M x="\operatorname{Var}(V_i) = 1/n"/>이고 두 learning rate가 모두 <M x="\eta"/>이다. 그러면 <M x="\lVert U \rVert^2 \approx n"/>이므로 한 step 이후의 출력이{" "}
                <M x="\eta r n"/>에 비례하여 커진다. Yang et al.(2022)의 maximal update parametrization(muP)은 <M x="\operatorname{Var}(V_i) = 1/n^2"/>, <M x="\eta_V = \eta/n"/>,{" "}
                <M x="\eta_U = \eta n"/>을 사용한다. 이때 <M x="\eta_V\lVert U \rVert^2 \to \eta"/>, <M x="\eta_U\lVert V \rVert^2 \to \eta"/>이고 <M x="V^{\top}U"/>의 분산은 <M x="1/n"/>이다. 따라서 width가 충분히 크면
                출력은 width와 무관하게 <M x="2\eta y"/>에 가까워지며, 두 layer가 모두 이 변화에 기여한다.
            </p>}/>
            <table>
                <caption>{t("Table 3. Median of |f'| over 101 random initializations after one step with η = 1 and y = 1", "표 3. η = 1, y = 1로 한 step을 수행한 뒤 |f'|의 median. 무작위 초깃값 101개에 대한 값이다")}</caption>
                <thead><tr><th>{t("width n", "width n")}</th><th>16</th><th>64</th><th>256</th><th>1024</th></tr></thead>
                <tbody>
                    <tr><th>{t("standard", "standard")}</th><td>15.9</td><td>67.1</td><td>225</td><td>1060</td></tr>
                    <tr><th>muP</th><td>1.77</td><td>1.93</td><td>1.98</td><td>2.01</td></tr>
                </tbody>
            </table>
            <T en={<p>
                For deeper networks the paper gives one rule per kind of layer. With <M x="n"/> the number of inputs of a layer, the variances are <M x="1/n"/> for input and hidden weights and <M x="1/n^2"/> for output weights. With Adam the
                learning rate is constant for input weights and bias, and proportional to <M x="1/n"/> for hidden and output weights. A learning rate selected on a narrow network can then be used for a wide one.
            </p>} ko={<p>
                더 깊은 신경망에 대해 이 논문은 layer의 종류마다 규칙을 정한다. Layer의 입력 수를 <M x="n"/>이라 하면 분산은 입력 layer와 hidden layer의 weight에서 <M x="1/n"/>, 출력 layer의 weight에서 <M x="1/n^2"/>이다. Adam의
                learning rate는 입력 layer의 weight와 bias에서는 일정하고, hidden layer와 출력 layer의 weight에서는 <M x="1/n"/>에 비례한다. 이렇게 하면 좁은 신경망에서 정한 learning rate를 넓은 신경망에 그대로 사용할 수 있다.
            </p>}/>

            <Algorithm code={`def train(θ, examples, η, β1, β2, ε, λ, B, T, T_w):
    m, v ← 0, 0                                  # 1
    for t in 0 .. T-1:
        batch ← next B examples of the shuffled set  # 2
        g ← gradient of the mean loss on batch   # 3
        η_t ← schedule(η, t, T, T_w)             # 4
        m ← β1 m + (1 - β1) g                    # 5
        v ← β2 v + (1 - β2) g²
        m̂ ← m / (1 - β1^(t+1))                   # 6
        v̂ ← v / (1 - β2^(t+1))
        θ ← (1 - η_t λ) θ - η_t m̂ / (√v̂ + ε)      # 7
    return θ`} steps={[
                {en: <>The state has the shape of the parameters. Adam stores two numbers per parameter, momentum one, SGD none.</>,
                    ko: <>상태의 크기는 파라미터와 같다. 파라미터마다 Adam은 수 두 개, momentum은 한 개를 저장하고, SGD는 저장하지 않는다.</>},
                {en: <>The set is shuffled again when it is exhausted.</>, ko: <>모든 example을 사용하면 다시 섞는다.</>},
                {en: <>Backpropagation. Its cost of a few forward passes on <M x="B"/> examples dominates that of the update.</>,
                    ko: <>Backpropagation으로 구한다. Example <M x="B"/>개에 대한 forward 계산 몇 번의 비용이 들며, 대개 update의 비용보다 크다.</>},
                {en: <>Warmup followed by a decreasing factor.</>, ko: <>Warmup 다음에 비율을 줄여 간다.</>},
                {en: <>Element-wise averages, <M x="O(P)"/> operations for <M x="P"/> parameters.</>, ko: <>원소별로 계산하는 평균이다. 파라미터가 <M x="P"/>개이면 연산 수는 <M x="O(P)"/>이다.</>},
                {en: <>The exponent counts from 1. With the exponent 0 the division would be by zero.</>, ko: <>지수는 1부터 센다. 지수가 0이면 0으로 나누게 된다.</>},
                {en: <>For Muon, this line is replaced for hidden matrices of size <M x="p \times q"/> by five iterations with <M x="O(pq \min(p, q))"/> operations each.</>,
                    ko: <>Muon에서는 크기가 <M x="p \times q"/>인 hidden layer의 행렬에 대해 이 줄을 반복 다섯 번으로 바꾼다. 반복 한 번의 연산 수는 <M x="O(pq \min(p, q))"/>이다.</>},
            ]}/>
            <T en={<p>
                In low precision, <M x="g^2"/> can underflow to 0 while <M x="g"/> does not. The step is then <M x="\hat m/\epsilon"/>, and with 16-bit numbers <M x="\epsilon = 10^{-8}"/> is itself rounded to 0. The states are
                therefore kept in 32-bit precision. A loss that becomes infinite cannot be repaired by later steps, because the averages contain the invalid value. Training must return to an earlier state with a smaller learning rate.
            </p>} ko={<p>
                낮은 정밀도에서는 <M x="g"/>가 0이 아니어도 <M x="g^2"/>이 0으로 underflow할 수 있다. 이때 step은 <M x="\hat m/\epsilon"/>이 되며, 16-bit 수에서는 <M x="\epsilon = 10^{-8}"/>도 0으로 반올림된다. 따라서 상태는
                32-bit 정밀도로 저장한다. Loss가 무한대가 되면 평균에 잘못된 값이 남으므로 이후의 step으로 회복할 수 없다. 이전 상태로 돌아가 더 작은 learning rate를 사용해야 한다.
            </p>}/>

            <h2>Demo</h2>
            <T en={<p>
                With two parameters, the figure shows the paths of the methods on a surface. On the quadratic, increase <M x="\kappa"/> and compare the numbers of steps with Table 1. With noise, all curves end in a
                fluctuation whose size depends on the learning rate. With the network, the same rules fit the torque{" "}
                <M x="\tau(q_1, q_2)"/> that gravity exerts on the shoulder of a two-link arm.
            </p>} ko={<p>
                파라미터가 두 개인 경우에는 곡면 위에서 각 방법의 경로를 비교한다. 이차함수에서 <M x="\kappa"/>를 키우면서 step 수를 표 1과 비교할 수 있다. Noise를 더하면 모든 곡선이 learning rate에 따라 정해지는 크기로 변동한다.
                신경망의 경우에는 같은 규칙으로 2-link arm의 어깨에 걸리는 중력 torque <M x="\tau(q_1, q_2)"/>를 학습한다.
            </p>}/>
            <OptimizationLab/>
            <table>
                <caption>{t("Table 4. Training loss after 600 steps on the network of Figure 1b: median over 5 initializations, for the best of three tested learning rates of each method and schedule", "표 4. 그림 1b의 신경망을 600 step 학습한 뒤의 loss. 초깃값 5개의 median이며, 방법과 schedule마다 시험한 learning rate 세 개 중 가장 좋은 결과이다")}</caption>
                <thead><tr><th>{t("method", "방법")}</th><th>{t("tested learning rates", "시험한 learning rate")}</th><th>constant</th><th>cosine</th></tr></thead>
                <tbody>
                    <tr><th>SGD</th><td>0.03, 0.1, 0.3</td><td>1.6·10⁻³ (0.3)</td><td>1.1·10⁻³ (0.3)</td></tr>
                    <tr><th>momentum, β = 0.9</th><td>0.01, 0.03, 0.1</td><td>4.6·10⁻⁴ (0.1)</td><td>4.9·10⁻⁴ (0.1)</td></tr>
                    <tr><th>Adam</th><td>0.003, 0.01, 0.03</td><td>1.9·10⁻⁴ (0.01)</td><td>1.0·10⁻⁴ (0.03)</td></tr>
                    <tr><th>Muon</th><td>0.003, 0.01, 0.03</td><td>6.0·10⁻⁵ (0.003)</td><td>3.6·10⁻⁶ (0.03)</td></tr>
                </tbody>
            </table>
            <T en={<p>
                With a decreasing schedule, Adam and Muon use a larger learning rate and end with a smaller loss than with a constant one. The ranking holds for this small regression problem and this number of steps. It is not a statement about other networks.
            </p>} ko={<p>
                Learning rate를 줄이는 schedule을 쓰면 Adam과 Muon은 더 큰 learning rate를 사용할 수 있고, 일정한 learning rate를 쓸 때보다 loss가 작다. 이 순위는 여기에서 사용한 작은 regression 문제와 step 수에 대한 결과이며, 다른
                신경망에서의 순위를 뜻하지 않는다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Local analysis.</strong> The rates hold for a quadratic with a fixed Hessian. The Hessian of a network changes during training. Cohen et al. (2021) observed that with full-batch gradient descent its largest eigenvalue often rises until it is
                    near <M x="2/\eta"/>, and that the loss still decreases over many steps although not in every step. The condition <M x="\eta < 2/\Lambda"/> at the initial point therefore does not describe the whole training.</li>
                <li><strong>Stationary points.</strong> For a non-convex objective the theorem on the decrease only shows that the gradient approaches 0. In the figure, start on the line <M x="\theta_1 = 0"/> of the saddle surface without noise. The gradient has no component along <M x="\theta_1"/>, and all methods
                    converge to the saddle point. Noise removes this case.</li>
                <li><strong>Learning rate.</strong> No method on this page removes the choice of the learning rate. On the network of Figure 1b, SGD diverges for <M x="\eta = 1"/> and momentum for <M x="\eta = 0.3"/>.</li>
                <li><strong>Training loss.</strong> A smaller training loss does not imply a smaller error on new data. That question is treated on the page <PageLink slug="generalization"/>.</li>
            </ul>} ko={<ul>
                <li><strong>국소적인 분석.</strong> 수렴 속도는 Hessian이 일정한 이차함수에 대한 결과이다. 신경망의 Hessian은 학습 중에 변한다. Cohen et al.(2021)은 전체 데이터를 사용하는 gradient descent에서 가장 큰 고윳값이 <M x="2/\eta"/> 근처까지
                    커지는 경우가 많고, 이때 loss가 매 step 감소하지는 않지만 긴 구간에서는 감소하는 현상을 관찰했다. 따라서 초깃값에서의 조건 <M x="\eta < 2/\Lambda"/>만으로는 학습 전체를 설명할 수 없다.</li>
                <li><strong>Stationary point.</strong> Convex가 아닌 목적함수에서 감소량에 대한 정리는 gradient가 0에 가까워진다는 것만 보인다. 그림의 saddle point 곡면에서 noise 없이 직선 <M x="\theta_1 = 0"/> 위의 점에서 시작하면 gradient에{" "}
                    <M x="\theta_1"/> 성분이 없으므로 모든 방법이 saddle point로 수렴한다. Noise가 있으면 이 경우는 생기지 않는다.</li>
                <li><strong>Learning rate.</strong> 이 페이지의 어떤 방법을 써도 learning rate는 선택해야 한다. 그림 1b의 신경망에서 SGD는 <M x="\eta = 1"/>, momentum은 <M x="\eta = 0.3"/>에서 발산한다.</li>
                <li><strong>학습 loss.</strong> 학습 loss가 작다고 해서 새로운 데이터에서의 오차가 작은 것은 아니다. 이 문제는 <PageLink slug="generalization"/> 페이지에서 다룬다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/foundations/optimization.py", code: python}, {path: "document/src/engine/optimization.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>H. Robbins, S. Monro, <a href="https://doi.org/10.1214/aoms/1177729586">A Stochastic Approximation Method</a>, Annals of Mathematical Statistics, 1951.</li>
                <li>B. T. Polyak, <a href="https://doi.org/10.1016/0041-5553(64)90137-5">Some methods of speeding up the convergence of iteration methods</a>, USSR Computational Mathematics and Mathematical Physics, 1964.</li>
                <li>D. P. Kingma, J. Ba, <a href="https://arxiv.org/abs/1412.6980">Adam: A Method for Stochastic Optimization</a>, ICLR, 2015.</li>
                <li>S. J. Reddi, S. Kale, S. Kumar, <a href="https://arxiv.org/abs/1904.09237">On the Convergence of Adam and Beyond</a>, ICLR, 2018.</li>
                <li>I. Loshchilov, F. Hutter, <a href="https://arxiv.org/abs/1711.05101">Decoupled Weight Decay Regularization</a>, ICLR, 2019.</li>
                <li>I. Loshchilov, F. Hutter, <a href="https://arxiv.org/abs/1608.03983">SGDR: Stochastic Gradient Descent with Warm Restarts</a>, ICLR, 2017.</li>
                <li>P. Goyal et al., <a href="https://arxiv.org/abs/1706.02677">Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour</a>, 2017.</li>
                <li>J. Cohen, S. Kaur, Y. Li, J. Z. Kolter, A. Talwalkar, <a href="https://arxiv.org/abs/2103.00065">Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability</a>, ICLR, 2021.</li>
                <li>K. Jordan et al., <a href="https://kellerjordan.github.io/posts/muon/">Muon: An optimizer for hidden layers in neural networks</a>, 2024.</li>
                <li>J. Liu et al., <a href="https://arxiv.org/abs/2502.16982">Muon is Scalable for LLM Training</a>, 2025.</li>
                <li>J. Bernstein, L. Newhouse, <a href="https://arxiv.org/abs/2409.20325">Old Optimizer, New Norm: An Anthology</a>, 2024.</li>
                <li>G. Yang et al., <a href="https://arxiv.org/abs/2203.03466">Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer</a>, 2022.</li>
            </ul>
        </>
    )
}

export default Optimization
