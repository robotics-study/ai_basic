import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import LinearLab from "../views/LinearLab"
import python from "../../../python/ai/foundations/linear.py?raw"
import typescript from "../engine/linear.ts?raw"

const LinearModels = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A linear model predicts from a weighted sum of the inputs. Neural networks end in such a model, and the loss functions with which they are
                trained are the ones derived here. This page treats regression and classification as models of a conditional probability distribution, derives the squared error and the
                cross-entropy from maximum likelihood, proves that both objectives are convex, and determines which classifications a linear model cannot represent.
            </p>} ko={<p>
                Linear model은 입력의 가중합으로 예측한다. 신경망의 마지막 layer가 이러한 모델이며, 신경망의 학습에 쓰는 loss도 여기에서 유도하는 것과 같다. 이
                페이지에서는 regression과 classification을 조건부 확률 분포에 대한 모델로 다룬다. Maximum likelihood에서 squared error와 cross-entropy를 유도하고, 두 목적함수가
                convex임을 증명하며, linear model이 표현할 수 없는 분류를 밝힌다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<>
                <p>
                    Given are <M x="N"/> pairs <M x="(x^{(n)}, y^{(n)})"/>, assumed to be independent samples of one unknown distribution. The input is a
                    vector <M x="x \in \mathbb{R}^d"/>. In regression the target is a real number. In classification it is one of <M x="K"/> classes. The same input can occur with different targets,
                    because measurements contain noise and because the input does not determine the target completely. The quantity to be
                    estimated is therefore the conditional distribution <M x="p(y \mid x)"/>, and a prediction is a statistic of it: the mean in regression and the most probable class in classification.
                </p>
                <p>
                    A model is a family of distributions <M x="p_\theta(y \mid x)"/>. A linear model lets the parameters of the distribution depend on <M x="x"/> only through{" "}
                    <M x="w^{\top} x + b"/>. The bias <M x="b"/> is the weight of an additional input that is always 1. It is therefore included in <M x="w"/> below, and{" "}
                    <M x="d"/> counts this input.
                </p>
            </>} ko={<>
                <p>
                    <M x="N"/>개의 쌍 <M x="(x^{(n)}, y^{(n)})"/>이 주어지며, 모두 알려지지 않은 하나의 분포에서 독립적으로 추출된 sample이라고 가정한다. 입력은 벡터{" "}
                    <M x="x \in \mathbb{R}^d"/>이다. Regression에서 target은 실수이고, classification에서는 <M x="K"/>개의 class 가운데 하나이다. 측정에는 noise가 있고 입력이 target을 완전히
                    결정하지도 않으므로, 같은 입력에 다른 target이 나타날 수 있다. 따라서 추정할 대상은 조건부 분포 <M x="p(y \mid x)"/>이다. 예측은 이 분포에서 계산한
                    통계량이며, regression에서는 평균, classification에서는 확률이 가장 큰 class이다.
                </p>
                <p>
                    모델은 분포의 집합 <M x="p_\theta(y \mid x)"/>이다. Linear model에서는 분포의 파라미터가 <M x="w^{\top} x + b"/>를 통해서만 <M x="x"/>에
                    의존한다. Bias <M x="b"/>는 값이 항상 1인 입력을 추가했을 때 그 입력의 weight와 같다. 이하에서는 bias를 <M x="w"/>에 포함하며, <M x="d"/>에는 이 입력도 들어간다.
                </p>
            </>}/>

            <h2>Maximum Likelihood</h2>
            <T en={<p>
                The likelihood is the probability, or the probability density, that the model assigns to the observed targets. Because the samples are independent, it is a product over the examples. Maximum likelihood
                selects the parameters for which it is largest. The logarithm is increasing and turns the product into a sum, so the
                selection is equivalent to the minimization of
            </p>} ko={<p>
                Likelihood는 관측된 target에 모델이 부여하는 확률 또는 확률 밀도이다. Sample이 독립이므로 example에 대한 곱이 된다. Maximum likelihood는 이 값이 가장 큰 파라미터를
                선택한다. 로그는 증가함수이고 곱을 합으로 바꾸므로, 다음 값을 최소화하는 것과 같다.
            </p>}/>
            <Equation x="J(\theta) = -\frac{1}{N} \log \prod_{n=1}^{N} p_\theta\big(y^{(n)} \mid x^{(n)}\big) = \frac{1}{N} \sum_{n=1}^{N} L_n(\theta), \qquad L_n(\theta) = -\log p_\theta\big(y^{(n)} \mid x^{(n)}\big)" terms={[
                ["J", t("objective, the mean negative log-likelihood", "목적함수. negative log-likelihood의 평균")],
                ["L_n", t("loss of example n", "n번째 example의 loss")],
                ["p_\\theta", t("distribution of the target predicted by the model", "모델이 예측하는 target의 분포")],
                ["\\theta", t("parameters of the model", "모델의 파라미터")],
                ["x^{(n)}, y^{(n)}", t("input and target of example n", "n번째 example의 입력과 target")],
                ["N", t("number of examples", "example의 수")],
            ]}/>
            <T en={<p>
                The definition only refers to the observed data. The following theorem states what the same objective measures on the distribution that generated them.
                For two distributions the Kullback–Leibler divergence is <M x="\operatorname{KL}(q \,\|\, p) = \mathbb{E}_{q}[\log q(y) - \log p(y)]"/>, and the entropy is{" "}
                <M x="H(q) = -\mathbb{E}_q[\log q(y)]"/>.
            </p>} ko={<p>
                이 정의는 관측된 데이터만 사용한다. 다음 정리는 같은 목적함수가 데이터를 생성한 분포에서 무엇을 나타내는지 설명한다. 두 분포의 Kullback–Leibler divergence는{" "}
                <M x="\operatorname{KL}(q \,\|\, p) = \mathbb{E}_{q}[\log q(y) - \log p(y)]"/>이고, entropy는 <M x="H(q) = -\mathbb{E}_q[\log q(y)]"/>이다.
            </p>}/>
            <Theorem title={t("expected negative log-likelihood", "negative log-likelihood의 기댓값")}>
                <T en={<p>
                    Let <M x="q(y \mid x)"/> be the true conditional distribution. For every fixed <M x="\theta"/> for which the expectations exist,{" "}
                    <M x="\mathbb{E}[J(\theta)] = \mathbb{E}_x\big[H(q(\cdot \mid x))\big] + \mathbb{E}_x\big[\operatorname{KL}(q(\cdot \mid x) \,\|\, p_\theta(\cdot \mid x))\big]"/>. The second term is nonnegative, and it is 0 only
                    if <M x="p_\theta(\cdot \mid x) = q(\cdot \mid x)"/> for almost every <M x="x"/>.
                </p>} ko={<p>
                    <M x="q(y \mid x)"/>를 실제 조건부 분포라 하자. 기댓값이 존재하는 모든 고정된 <M x="\theta"/>에 대해{" "}
                    <M x="\mathbb{E}[J(\theta)] = \mathbb{E}_x\big[H(q(\cdot \mid x))\big] + \mathbb{E}_x\big[\operatorname{KL}(q(\cdot \mid x) \,\|\, p_\theta(\cdot \mid x))\big]"/>이다. 둘째 항은
                    음수가 아니며, 거의 모든 <M x="x"/>에서 <M x="p_\theta(\cdot \mid x) = q(\cdot \mid x)"/>일 때만 0이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<>
                    <p>
                        The examples have the same distribution, so <M x="\mathbb{E}[J] = \mathbb{E}_x \mathbb{E}_{y \sim q}[-\log p_\theta(y \mid x)]"/>. Writing{" "}
                        <M x="-\log p_\theta = -\log q + (\log q - \log p_\theta)"/> gives the two terms.
                    </p>
                    <p>
                        The inequality <M x="\log u \le u - 1"/> holds for <M x="u > 0"/>, with equality only at <M x="u = 1"/>. With <M x="u = p_\theta / q"/> it gives{" "}
                        <M x="-\operatorname{KL} = \mathbb{E}_q[\log (p_\theta / q)] \le \mathbb{E}_q[p_\theta / q] - 1 \le 0"/>. The last step holds because the sum or
                        integral of <M x="p_\theta"/> over the values with <M x="q > 0"/> is at most 1. Equality requires <M x="p_\theta = q"/> wherever <M x="q > 0"/>, and since both have total mass 1, the distributions agree.
                    </p>
                </>} ko={<>
                    <p>
                        모든 example의 분포가 같으므로 <M x="\mathbb{E}[J] = \mathbb{E}_x \mathbb{E}_{y \sim q}[-\log p_\theta(y \mid x)]"/>이다.{" "}
                        <M x="-\log p_\theta = -\log q + (\log q - \log p_\theta)"/>로 쓰면 두 항을 얻는다.
                    </p>
                    <p>
                        <M x="u > 0"/>에서 <M x="\log u \le u - 1"/>이고 등호는 <M x="u = 1"/>에서만 성립한다. <M x="u = p_\theta / q"/>를 대입하면{" "}
                        <M x="-\operatorname{KL} = \mathbb{E}_q[\log (p_\theta / q)] \le \mathbb{E}_q[p_\theta / q] - 1 \le 0"/>이다. 마지막 부등식은 <M x="q > 0"/>인 값에 대한{" "}
                        <M x="p_\theta"/>의 합 또는 적분이 1 이하이기 때문에 성립한다. 등호가 성립하려면 <M x="q > 0"/>인 곳에서 <M x="p_\theta = q"/>여야 하고, 두 분포의 전체 질량이 모두 1이므로 두 분포는 같다.
                    </p>
                </>}/>
            </Proof>
            <T en={<p>
                The entropy term does not depend on the model. It is the smallest expected loss that any model can attain, and it is positive when the classes overlap. Each assumption about the noise gives one loss, as
                Table 1 shows. The derivative with respect to the predicted parameter has the same form, prediction minus target, in three of the four cases. The derivative of the Laplace loss has constant magnitude, so a single outlier has bounded
                influence.
            </p>} ko={<p>
                Entropy 항은 모델에 의존하지 않는다. 이 값은 어떤 모델로도 더 줄일 수 없는 기대 loss이며, class가 겹치면 0보다 크다. 표 1과 같이 noise에 대한 가정마다 하나의 loss가 정해진다. 네 경우 중 세
                경우에서 예측한 파라미터에 대한 미분은 예측에서 target을 뺀 같은 형태이다. Laplace 분포의 loss는 미분의 크기가 일정하므로 outlier 하나의 영향이 제한된다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Loss for an assumed distribution of the target, without terms that do not depend on z = wᵀx", "표 1. Target의 분포에 대한 가정과 loss. z = wᵀx에 의존하지 않는 항은 생략")}</caption>
                <thead><tr><th>{t("target", "target")}</th><th>{t("distribution", "분포")}</th><th>{t("loss", "loss")}</th><th><M x="\partial L / \partial z"/></th></tr></thead>
                <tbody>
                    <tr><th>{t("real number", "실수")}</th><td>{t("Gaussian, mean z, variance 1", "Gaussian. 평균 z, 분산 1")}</td><td><M x="\tfrac{1}{2}(y - z)^2"/></td><td><M x="z - y"/></td></tr>
                    <tr><th>{t("real number", "실수")}</th><td>{t("Laplace, location z, scale 1", "Laplace. 위치 z, scale 1")}</td><td><M x="|y - z|"/></td><td><M x="\operatorname{sign}(z - y)"/></td></tr>
                    <tr><th>{t("0 or 1", "0 또는 1")}</th><td>{t("Bernoulli, p = σ(z)", "Bernoulli. p = σ(z)")}</td><td><M x="\log(1 + e^z) - yz"/></td><td><M x="\sigma(z) - y"/></td></tr>
                    <tr><th>{t("count", "횟수")}</th><td>{t("Poisson, rate exp(z)", "Poisson. rate exp(z)")}</td><td><M x="e^z - yz"/></td><td><M x="e^z - y"/></td></tr>
                </tbody>
            </table>

            <h2>{t("Linear Regression", "Linear regression")}</h2>
            <T en={<p>
                Let the target be a linear function of the input plus Gaussian noise, <M x="y = w^{\top} x + \varepsilon"/> with{" "}
                <M x="\varepsilon \sim \mathcal{N}(0, \sigma^2)"/>. The inputs form the rows of a matrix <M x="X \in \mathbb{R}^{N \times d}"/> and the targets a vector <M x="y \in \mathbb{R}^N"/>. Inserting the Gaussian density in the
                objective gives
            </p>} ko={<p>
                Target이 입력의 선형 함수에 Gaussian noise를 더한 값이라고 하자. 즉 <M x="y = w^{\top} x + \varepsilon"/>, <M x="\varepsilon \sim \mathcal{N}(0, \sigma^2)"/>이다. 입력을
                행으로 쌓은 행렬을 <M x="X \in \mathbb{R}^{N \times d}"/>, target의 벡터를 <M x="y \in \mathbb{R}^N"/>이라 한다. 목적함수에 Gaussian의 밀도를 대입하면 다음을 얻는다.
            </p>}/>
            <Equation x="J(w, \sigma^2) = \frac{1}{2} \log (2\pi\sigma^2) + \frac{1}{2 \sigma^2 N} \lVert y - Xw \rVert^2" terms={[
                ["w", t("weights, including the bias", "weight. bias를 포함한다")],
                ["\\sigma^2", t("variance of the noise", "noise의 분산")],
                ["X", t("inputs, one example per row, N × d", "입력. example마다 한 행. N × d")],
                ["y", t("vector of the N targets", "target N개의 벡터")],
                ["J", t("mean negative log-likelihood", "negative log-likelihood의 평균")],
            ]}/>
            <Theorem title={t("least squares is maximum likelihood under Gaussian noise", "Gaussian noise에서 least squares와 maximum likelihood")}>
                <T en={<p>
                    If the columns of <M x="X"/> are linearly independent and the residual of the solution is not 0, the objective has exactly one minimizer,{" "}
                    <M x="\hat w = (X^{\top} X)^{-1} X^{\top} y"/> and <M x="\hat\sigma^2 = \tfrac{1}{N} \lVert y - X \hat w \rVert^2"/>. The weights <M x="\hat w"/> do not depend on <M x="\sigma^2"/>.
                </p>} ko={<p>
                    <M x="X"/>의 열이 linearly independent하고 해의 잔차가 0이 아니면 목적함수의 최소점은 하나뿐이며,{" "}
                    <M x="\hat w = (X^{\top} X)^{-1} X^{\top} y"/>, <M x="\hat\sigma^2 = \tfrac{1}{N} \lVert y - X \hat w \rVert^2"/>이다. <M x="\hat w"/>는 <M x="\sigma^2"/>에 의존하지 않는다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<ol>
                    <li>For every <M x="\sigma^2"/> the objective is an increasing function of <M x="\lVert y - Xw \rVert^2"/>, so the weights minimize the sum of squares. If <M x="Xv = 0"/> then <M x="v = 0"/>,
                        hence <M x="v^{\top} X^{\top} X v = \lVert Xv \rVert^2 > 0"/> for <M x="v \ne 0"/>, and <M x="X^{\top} X"/> is invertible.</li>
                    <li>Let <M x="r = y - X\hat w"/>. By the definition of <M x="\hat w"/>, <M x="X^{\top} r = X^{\top} y - X^{\top} X \hat w = 0"/>: the residual is orthogonal to every column of <M x="X"/>.</li>
                    <li>For any <M x="w"/>, <M x="y - Xw = r + X(\hat w - w)"/>. The two parts are orthogonal by step 2, so{" "}
                        <M x="\lVert y - Xw \rVert^2 = \lVert r \rVert^2 + \lVert X(\hat w - w) \rVert^2"/>. The second term is 0 only for <M x="w = \hat w"/>.</li>
                    <li>With <M x="w = \hat w"/>, the derivative of <M x="J"/> by <M x="\sigma^2"/> is{" "}
                        <M x="\frac{1}{2\sigma^2} - \frac{\lVert r \rVert^2}{2 N \sigma^4}"/>. It is negative below <M x="\lVert r \rVert^2 / N"/> and positive above it.</li>
                </ol>} ko={<ol>
                    <li>모든 <M x="\sigma^2"/>에서 목적함수는 <M x="\lVert y - Xw \rVert^2"/>의 증가함수이므로, 최적의 weight는 제곱합을 최소화한다. <M x="Xv = 0"/>이면 <M x="v = 0"/>이다. 따라서{" "}
                        <M x="v \ne 0"/>일 때 <M x="v^{\top} X^{\top} X v = \lVert Xv \rVert^2 > 0"/>이고 <M x="X^{\top} X"/>의 역행렬이 존재한다.</li>
                    <li><M x="r = y - X\hat w"/>라 하자. <M x="\hat w"/>의 정의에서 <M x="X^{\top} r = X^{\top} y - X^{\top} X \hat w = 0"/>이다. 즉 잔차는 <M x="X"/>의 모든 열과 직교한다.</li>
                    <li>임의의 <M x="w"/>에 대해 <M x="y - Xw = r + X(\hat w - w)"/>이다. 2에 의해 두 항이 직교하므로{" "}
                        <M x="\lVert y - Xw \rVert^2 = \lVert r \rVert^2 + \lVert X(\hat w - w) \rVert^2"/>이다. 둘째 항은 <M x="w = \hat w"/>일 때만 0이다.</li>
                    <li><M x="w = \hat w"/>일 때 <M x="J"/>를 <M x="\sigma^2"/>으로 미분하면 <M x="\frac{1}{2\sigma^2} - \frac{\lVert r \rVert^2}{2 N \sigma^4}"/>이다. 이 값은{" "}
                        <M x="\lVert r \rVert^2 / N"/>보다 작은 곳에서 음수이고 큰 곳에서 양수이다.</li>
                </ol>}/>
            </Proof>
            <T en={<p>
                The equation <M x="X^{\top} X \hat w = X^{\top} y"/> is called the normal equations. Geometrically, <M x="X \hat w"/> is the orthogonal projection of <M x="y"/> onto the space spanned by the columns of{" "}
                <M x="X"/>. The variance estimate is too small on average. The residual equals <M x="(I - P)\varepsilon"/>, where <M x="P"/> is this projection, and the trace of{" "}
                <M x="I - P"/> is <M x="N - d"/>. Therefore <M x="\mathbb{E}[\hat\sigma^2] = \frac{N - d}{N} \sigma^2"/>, because the fit has
                already absorbed part of the noise. This is a first instance of a training error that underestimates the error on new data. The general case is treated on the page <PageLink slug="generalization"/>.
            </p>} ko={<p>
                식 <M x="X^{\top} X \hat w = X^{\top} y"/>를 normal equation이라 한다. 기하학적으로 <M x="X \hat w"/>는 <M x="y"/>를 <M x="X"/>의 열이 생성하는 공간에 직교 투영한
                벡터이다. 분산의 추정값은 평균적으로 실제보다 작다. 이 투영을 <M x="P"/>라 하면 잔차는 <M x="(I - P)\varepsilon"/>이고 <M x="I - P"/>의 trace는 <M x="N - d"/>이다. 따라서{" "}
                <M x="\mathbb{E}[\hat\sigma^2] = \frac{N - d}{N} \sigma^2"/>이다. Noise의 일부에도 weight가 맞추어졌기 때문이다. 이는 학습 오차가 새로운 데이터에서의 오차보다 작게 나타나는 예이며, 일반적인 경우는{" "}
                <PageLink slug="generalization"/> 페이지에서 다룬다.
            </p>}/>
            <Example title={t("a line through three points", "점 세 개를 지나는 직선의 추정")}>
                <T en={<p>
                    The pairs are (0, 1), (1, 2) and (2, 2), and the model is <M x="w_0 + w_1 x"/>. Each row of <M x="X"/> is <M x="(1, x)"/>, so
                </p>} ko={<p>
                    쌍은 (0, 1), (1, 2), (2, 2)이고 모델은 <M x="w_0 + w_1 x"/>이다. <M x="X"/>의 각 행은 <M x="(1, x)"/>이므로 다음과 같다.
                </p>}/>
                <Equation x="X^{\top} X = \begin{pmatrix} 3 & 3 \\ 3 & 5 \end{pmatrix}, \quad X^{\top} y = \begin{pmatrix} 5 \\ 6 \end{pmatrix}, \quad \hat w = \frac{1}{6} \begin{pmatrix} 5 & -3 \\ -3 & 3 \end{pmatrix} \begin{pmatrix} 5 \\ 6 \end{pmatrix} = \begin{pmatrix} 7/6 \\ 1/2 \end{pmatrix}" terms={[
                    ["X^{\\top} X", t("contains N, the sum of x and the sum of x²", "N, x의 합, x²의 합으로 이루어진 행렬")],
                    ["X^{\\top} y", t("contains the sum of y and the sum of xy", "y의 합과 xy의 합으로 이루어진 벡터")],
                    ["\\hat w", t("estimated intercept and slope", "추정한 절편과 기울기")],
                ]}/>
                <T en={<p>
                    The predictions are 7/6, 5/3 and 13/6, and the residuals are −1/6, 1/3 and −1/6. Their sum is 0, and their products with{" "}
                    <M x="x = (0, 1, 2)"/> also sum to 0, as step 2 of the proof requires. The variance estimate is{" "}
                    <M x="\hat\sigma^2 = \tfrac{1}{3}(\tfrac{1}{36} + \tfrac{4}{36} + \tfrac{1}{36}) = \tfrac{1}{18}"/>. The unbiased estimate divides by <M x="N - d = 1"/> instead of 3 and gives 1/6.
                </p>} ko={<p>
                    예측값은 7/6, 5/3, 13/6이고 잔차는 −1/6, 1/3, −1/6이다. 잔차의 합은 0이고 <M x="x = (0, 1, 2)"/>와의 곱을 더한 값도 0이다. 이는 증명의 2와 일치한다. 분산의 추정값은{" "}
                    <M x="\hat\sigma^2 = \tfrac{1}{3}(\tfrac{1}{36} + \tfrac{4}{36} + \tfrac{1}{36}) = \tfrac{1}{18}"/>이다. 3 대신 <M x="N - d = 1"/>로 나눈 unbiased 추정값은 1/6이다.
                </p>}/>
            </Example>

            <h2>{t("Softmax Regression and Cross-Entropy", "Softmax regression과 cross-entropy")}</h2>
            <T en={<p>
                For <M x="K"/> classes the model needs <M x="K"/> probabilities that are positive and sum to 1. A linear model first computes one real number per class,{" "}
                <M x="z = Wx"/>, where row <M x="k"/> of <M x="W \in \mathbb{R}^{K \times d}"/> contains the weights of class <M x="k"/>. These numbers are called scores or logits. The softmax function converts them into a
                distribution, and the negative logarithm of the probability of the label is the loss:
            </p>} ko={<p>
                Class가 <M x="K"/>개이면 모델은 합이 1인 양수 <M x="K"/>개를 출력해야 한다. Linear model은 먼저 class마다 실수 하나를 계산한다. 즉 <M x="z = Wx"/>이며,{" "}
                <M x="W \in \mathbb{R}^{K \times d}"/>의 <M x="k"/>번째 행이 class <M x="k"/>의 weight이다. 이 값을 score 또는 logit이라 한다. Softmax 함수는 score를 확률 분포로 바꾸고, label에 부여된 확률의
                로그에 음의 부호를 붙인 값이 loss이다.
            </p>}/>
            <Equation x="p_j = \frac{e^{z_j}}{\sum_{i=1}^{K} e^{z_i}}, \qquad L = -\log p_y = -z_y + \log \sum_{i=1}^{K} e^{z_i}" terms={[
                ["z_j", t("score of class j", "class j의 score")],
                ["p_j", t("predicted probability of class j", "class j의 예측 확률")],
                ["K", t("number of classes", "class의 수")],
                ["i", t("summation index over the classes", "class에 대한 합의 index")],
                ["y", t("label of the example", "example의 label")],
                ["L", t("loss of the example, called the cross-entropy", "example의 loss. cross-entropy라고 한다")],
            ]}/>
            <T en={<>
                <p>
                    The assumption behind the model is that the logarithm of the ratio of two class probabilities is linear in the input: <M x="\log (p_j / p_k) = (w_j - w_k)^{\top} x"/>. Adding the same vector to
                    every row of <M x="W"/> adds the same number to all scores and leaves <M x="p"/> unchanged, so the parameters are not unique. For <M x="K = 2"/> only the difference{" "}
                    <M x="w = w_1 - w_0"/> matters, and the model becomes logistic regression, <M x="p(y = 1 \mid x) = \sigma(w^{\top} x)"/> with the logistic sigmoid <M x="\sigma(z) = 1/(1 + e^{-z})"/>.
                </p>
                <p>
                    The predicted class is the one with the largest score, since the softmax preserves the order. The loss is close to 0 when <M x="p_y"/> is close to 1. It equals <M x="\log K"/> for the uniform
                    prediction and grows without bound as <M x="p_y \to 0"/>. The derivative follows from the second form of the loss:
                </p>
            </>} ko={<>
                <p>
                    이 모델의 가정은 두 class의 확률의 비에 로그를 취한 값이 입력의 선형 함수라는 것이다. 즉 <M x="\log (p_j / p_k) = (w_j - w_k)^{\top} x"/>이다. <M x="W"/>의 모든 행에 같은
                    벡터를 더하면 모든 score에 같은 수가 더해지고 <M x="p"/>는 변하지 않으므로, 파라미터는 유일하지 않다. <M x="K = 2"/>이면 차이 <M x="w = w_1 - w_0"/>만 결과에 영향을 주며, 모델은 logistic
                    regression <M x="p(y = 1 \mid x) = \sigma(w^{\top} x)"/>가 된다. 여기서 <M x="\sigma(z) = 1/(1 + e^{-z})"/>는 logistic sigmoid이다.
                </p>
                <p>
                    Softmax는 순서를 보존하므로 예측 class는 score가 가장 큰 class이다. Loss는 <M x="p_y"/>가 1에 가까우면 0에 가깝고, 균등한 예측에서는 <M x="\log K"/>이며, <M x="p_y \to 0"/>이면 한없이
                    커진다. 미분은 loss의 두 번째 형태에서 얻는다.
                </p>
            </>}/>
            <Equation x="\frac{\partial L}{\partial z_j} = \frac{e^{z_j}}{\sum_i e^{z_i}} - \mathbb{1}[j = y] = p_j - \mathbb{1}[j = y], \qquad \nabla_W J = \frac{1}{N} \sum_{n=1}^{N} \big(p^{(n)} - e_{y^{(n)}}\big) \big(x^{(n)}\big)^{\!\top}" terms={[
                ["\\mathbb{1}[j = y]", t("indicator, 1 if j = y and 0 otherwise", "indicator function. j = y이면 1, 그렇지 않으면 0")],
                ["p_j, z_j", t("predicted probability and score of class j", "class j의 예측 확률과 score")],
                ["\\nabla_W J", t("gradient of the objective, a K × d matrix like W", "목적함수의 gradient. W와 같은 K × d 행렬")],
                ["p^{(n)}", t("vector of the predicted probabilities for example n", "n번째 example에 대한 예측 확률의 벡터")],
                ["e_{y^{(n)}}", t("one-hot vector of the label: 1 at the label and 0 elsewhere", "label의 one-hot 벡터. label 위치에서 1, 나머지에서 0")],
                ["L, y", t("loss and label of one example", "example 하나의 loss와 label")],
            ]}/>
            <T en={<>
                <p>
                    The second equation is the chain rule applied to <M x="z_j = \sum_i W_{ji} x_i"/>, in which <M x="W_{ji}"/> is multiplied by <M x="x_i"/>. The derivative by the scores is negative for the label,
                    positive for all other classes, and its components sum to 0. Its magnitude does not vanish when the prediction is confidently wrong. A squared error applied to a saturating output does not have this property: for{" "}
                    <M x="\tfrac{1}{2}(\sigma(z) - y)^2"/> the derivative <M x="(\sigma(z) - y)\,\sigma(z)(1 - \sigma(z))"/> tends to 0 both for correct and for wrong confident predictions.
                </p>
                <p>
                    At a minimum the gradient is 0. For the constant input this states that the mean predicted probability of each class equals the relative frequency of the class in the training data. For every other input{" "}
                    <M x="x_i"/>, the sum of <M x="p_k x_i"/> over all examples equals the sum of <M x="x_i"/> over the examples of class <M x="k"/>.
                </p>
            </>} ko={<>
                <p>
                    둘째 식은 <M x="z_j = \sum_i W_{ji} x_i"/>에 chain rule을 적용한 결과이며, 이 식에서 <M x="W_{ji}"/>에는 <M x="x_i"/>가 곱해져 있다. Score에 대한 미분은 label에서 음수, 나머지 class에서 양수이고
                    성분의 합은 0이다. 잘못된 class에 큰 확률을 부여한 경우에도 미분의 크기는 0에 가까워지지 않는다. Saturation이 있는 출력에 squared error를 적용하면 이 성질이 성립하지 않는다.{" "}
                    <M x="\tfrac{1}{2}(\sigma(z) - y)^2"/>의 미분 <M x="(\sigma(z) - y)\,\sigma(z)(1 - \sigma(z))"/>는 확률이 0 또는 1에 가까우면 예측이 맞든 틀리든 0에 가까워진다.
                </p>
                <p>
                    최소점에서는 gradient가 0이다. 값이 항상 1인 입력에 대해 이 조건을 쓰면, 각 class의 예측 확률의 평균이 학습 데이터에서 그 class가 차지하는 비율과 같다. 다른 입력 <M x="x_i"/>에
                    대해서는 <M x="p_k x_i"/>를 모든 example에 대해 더한 값이 class <M x="k"/>에 속한 example의 <M x="x_i"/>를 더한 값과 같다.
                </p>
            </>}/>
            <Example title={t("one step for three classes", "class가 세 개일 때의 한 step")}>
                <T en={<p>
                    The input is <M x="x = (1, 2)"/>, the label is class 1, and the rows of <M x="W"/> are <M x="(1, 0)"/>, <M x="(0, 1)"/> and <M x="(-2, 1)"/>. The scores are{" "}
                    <M x="z = (1, 2, 0)"/>. The exponentials 2.7183, 7.3891 and 1 sum to 11.1073, so
                </p>} ko={<p>
                    입력은 <M x="x = (1, 2)"/>, label은 class 1이고, <M x="W"/>의 행은 <M x="(1, 0)"/>, <M x="(0, 1)"/>, <M x="(-2, 1)"/>이다. Score는 <M x="z = (1, 2, 0)"/>이다. 지수 함수의 값은
                    2.7183, 7.3891, 1이고 합은 11.1073이므로 다음을 얻는다.
                </p>}/>
                <Equation x="\begin{gathered} p = \begin{pmatrix} 0.2447 \\ 0.6652 \\ 0.0900 \end{pmatrix}, \quad L = -\log 0.2447 = 1.4076 \\ \nabla_W L = \begin{pmatrix} -0.7553 \\ 0.6652 \\ 0.0900 \end{pmatrix} \begin{pmatrix} 1 & 2 \end{pmatrix} = \begin{pmatrix} -0.7553 & -1.5105 \\ 0.6652 & 1.3305 \\ 0.0900 & 0.1801 \end{pmatrix} \end{gathered}" terms={[
                    ["p", t("predicted probabilities", "예측 확률")],
                    ["L", t("loss for label 1", "label이 1일 때의 loss")],
                    ["\\nabla_W L", t("gradient: the vector p minus the one-hot vector, times the input", "gradient. p에서 one-hot 벡터를 뺀 벡터와 입력의 outer product")],
                ]}/>
                <T en={<p>
                    A gradient step with <M x="\eta = 0.1"/> changes the scores by <M x="-\eta \lVert x \rVert^2 (p - e_1)"/>, that is by <M x="-0.5\,(p - e_1)"/>. The new scores are{" "}
                    <M x="(1.3776, 1.6674, -0.0450)"/>. The probability of class 1 rises to 0.3880 and the loss falls to 0.9467.
                </p>} ko={<p>
                    <M x="\eta = 0.1"/>인 gradient step은 score를 <M x="-\eta \lVert x \rVert^2 (p - e_1)"/>, 즉 <M x="-0.5\,(p - e_1)"/>만큼 바꾼다. 새로운 score는{" "}
                    <M x="(1.3776, 1.6674, -0.0450)"/>이다. Class 1의 확률은 0.3880으로 커지고 loss는 0.9467로 줄어든다.
                </p>}/>
            </Example>

            <h2>{t("Convexity of the Objective", "목적함수의 convexity")}</h2>
            <T en={<p>
                Softmax regression has no closed-form solution, because the scores appear inside exponentials. An iterative method is needed, and the question is whether it can stop at a point that is not a global minimum. A function is convex if it lies below
                every chord. For a twice differentiable function this holds if and only if its second derivative along every line is nonnegative. At a point where the gradient of a convex function is 0, the function attains its global minimum.
            </p>} ko={<p>
                Softmax regression의 score는 지수 함수 안에 있으므로 해를 닫힌 식으로 쓸 수 없다. 따라서 반복법이 필요하고, 반복이 global minimum이 아닌 점에서 멈출 수 있는지가 문제가 된다. 함수의 그래프가 모든 현의 아래에 있으면
                convex라고 한다. 두 번 미분 가능한 함수에서는 모든 직선 방향의 이계 미분이 0 이상인 것과 같은 조건이다. Convex 함수의 gradient가 0인 점에서 함수는 global minimum을 갖는다.
            </p>}/>
            <Theorem title={t("the cross-entropy of a linear model is convex", "linear model의 cross-entropy는 convex이다")}>
                <T en={<p>
                    The objective <M x="J(W)"/> of softmax regression is convex. For logistic regression its Hessian satisfies{" "}
                    <M x="0 \preceq \nabla^2 J(w) \preceq \tfrac{1}{4N} X^{\top} X"/>.
                </p>} ko={<p>
                    Softmax regression의 목적함수 <M x="J(W)"/>는 convex이다. Logistic regression에서 Hessian은{" "}
                    <M x="0 \preceq \nabla^2 J(w) \preceq \tfrac{1}{4N} X^{\top} X"/>를 만족한다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<ol>
                    <li>A mean of convex functions is convex, so one example suffices. Along a line <M x="W + sV"/> the scores are <M x="z + s v"/> with <M x="v = Vx"/>. Let{" "}
                        <M x="\phi(s) = -z_y - s v_y + \log \sum_i e^{z_i + s v_i}"/>.</li>
                    <li>The first derivative is <M x="\phi'(s) = -v_y + \sum_i p_i v_i"/>, where <M x="p"/> is the softmax of <M x="z + sv"/>. Along the line,{" "}
                        <M x="\frac{d p_i}{ds} = p_i \big(v_i - \sum_k p_k v_k\big)"/> by the quotient rule.</li>
                    <li>Hence <M x="\phi''(s) = \sum_i p_i v_i^2 - \big(\sum_i p_i v_i\big)^2"/>. This is the variance of a random variable that takes the value <M x="v_i"/> with probability <M x="p_i"/>, so it is nonnegative.</li>
                    <li>For two classes with scores 0 and <M x="w^{\top}x"/>, a direction <M x="u"/> gives <M x="v = (0, u^{\top} x)"/> and the variance <M x="p(1 - p)(u^{\top} x)^2"/>. Since{" "}
                        <M x="p(1 - p) \le 1/4"/>, the mean over the examples is at most <M x="\frac{1}{4N} \lVert Xu \rVert^2"/>.</li>
                </ol>} ko={<ol>
                    <li>Convex 함수의 평균은 convex이므로 example 하나에 대해 보이면 충분하다. 직선 <M x="W + sV"/>를 따라 score는 <M x="z + s v"/>이고 <M x="v = Vx"/>이다.{" "}
                        <M x="\phi(s) = -z_y - s v_y + \log \sum_i e^{z_i + s v_i}"/>라 하자.</li>
                    <li>일계 미분은 <M x="\phi'(s) = -v_y + \sum_i p_i v_i"/>이고 <M x="p"/>는 <M x="z + sv"/>의 softmax이다. 몫의 미분법에 의해 이 직선을 따라{" "}
                        <M x="\frac{d p_i}{ds} = p_i \big(v_i - \sum_k p_k v_k\big)"/>이다.</li>
                    <li>따라서 <M x="\phi''(s) = \sum_i p_i v_i^2 - \big(\sum_i p_i v_i\big)^2"/>이다. 이는 확률 <M x="p_i"/>로 값 <M x="v_i"/>를 갖는 확률 변수의 분산이므로 0 이상이다.</li>
                    <li>Class가 둘이고 score가 0과 <M x="w^{\top}x"/>일 때, 방향 <M x="u"/>에 대해 <M x="v = (0, u^{\top} x)"/>이고 분산은 <M x="p(1 - p)(u^{\top} x)^2"/>이다.{" "}
                        <M x="p(1 - p) \le 1/4"/>이므로 example에 대한 평균은 <M x="\frac{1}{4N} \lVert Xu \rVert^2"/> 이하이다.</li>
                </ol>}/>
            </Proof>
            <T en={<p>
                Convexity excludes local minima that are not global, but it does not guarantee that a minimum exists. The data are linearly separable if some <M x="w"/> satisfies <M x="w^{\top} x^{(n)} > 0"/> for all examples of
                class 1 and <M x="w^{\top} x^{(n)} < 0"/> for all others.
            </p>} ko={<p>
                Convexity는 global minimum이 아닌 local minimum을 배제하지만 최솟값의 존재를 보장하지는 않는다. Class 1의 모든 example에서 <M x="w^{\top} x^{(n)} > 0"/>이고 나머지 모든 example에서{" "}
                <M x="w^{\top} x^{(n)} < 0"/>인 <M x="w"/>가 존재하면 데이터가 linearly separable하다고 한다.
            </p>}/>
            <Theorem title={t("separable data have no maximum likelihood estimate", "separable한 데이터에는 maximum likelihood 추정값이 없다")}>
                <T en={<p>
                    If the data are linearly separable, the infimum of the logistic objective is 0 and is not attained by any <M x="w"/>.
                </p>} ko={<p>
                    데이터가 linearly separable하면 logistic regression의 목적함수의 infimum은 0이고, 이 값을 갖는 <M x="w"/>는 존재하지 않는다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Set <M x="m_n = w^{\top} x^{(n)}"/> for class 1 and <M x="m_n = -w^{\top} x^{(n)}"/> for class 0. In both cases the loss is <M x="\log(1 + e^{-m_n})"/>, which is positive for every finite{" "}
                    <M x="w"/>. If <M x="w"/> separates the data, all <M x="m_n"/> are positive, and <M x="cw"/> gives the loss <M x="\log(1 + e^{-c m_n})"/>, which tends to 0 as{" "}
                    <M x="c \to \infty"/>.
                </p>} ko={<p>
                    Class 1에서 <M x="m_n = w^{\top} x^{(n)}"/>, class 0에서 <M x="m_n = -w^{\top} x^{(n)}"/>이라 하자. 두 경우 모두 loss는 <M x="\log(1 + e^{-m_n})"/>이고, 유한한 모든 <M x="w"/>에서
                    양수이다. <M x="w"/>가 데이터를 분리하면 모든 <M x="m_n"/>이 양수이므로, <M x="cw"/>의 loss <M x="\log(1 + e^{-c m_n})"/>은 <M x="c \to \infty"/>일 때 0에 가까워진다.
                </p>}/>
            </Proof>
            <T en={<p>
                Albert and Anderson (1984) classify the data configurations for which the estimate exists. In the separable case gradient descent increases the norm of the weights without bound, and the predicted probabilities approach 0 and 1 even where the
                data do not justify such confidence. Soudry et al. (2018) prove that for almost all separable data sets the direction <M x="w / \lVert w \rVert"/> nevertheless converges, namely to the separating hyperplane with the largest distance to the data. Adding{" "}
                <M x="\tfrac{\lambda}{2} \lVert w \rVert^2"/> with <M x="\lambda > 0"/> to the objective makes it grow in every direction, so a minimizer exists and, because the sum is strictly convex, it is unique.
            </p>} ko={<p>
                추정값이 존재하는 데이터의 조건은 Albert and Anderson(1984)이 분류했다. Separable한 경우 gradient descent는 weight의 norm을 한없이 키우며, 예측 확률은 데이터가 그만한 근거를 주지 않는 곳에서도 0과 1에 가까워진다.
                Soudry et al.(2018)은 거의 모든 separable 데이터에서 방향 <M x="w / \lVert w \rVert"/>는 수렴하며, 그 극한이 데이터와의 거리가 가장 큰 hyperplane임을 증명했다. 목적함수에{" "}
                <M x="\lambda > 0"/>인 <M x="\tfrac{\lambda}{2} \lVert w \rVert^2"/>을 더하면 모든 방향으로 값이 커지므로 최소점이 존재하고, 합이 strictly convex이므로 최소점은 하나이다.
            </p>}/>

            <h2>Gradient Descent</h2>
            <T en={<p>
                Gradient descent repeats <M x="w \leftarrow w - \eta \nabla J(w)"/> with a learning rate <M x="\eta > 0"/>. The objective decreases in every step at which the gradient is not 0 if <M x="\eta < 2/\Lambda"/>, where{" "}
                <M x="\Lambda"/> bounds the eigenvalues of the Hessian. The page <PageLink slug="optimization"/> proves this statement and derives the rate of convergence. For logistic regression the convexity theorem provides the bound from the data
                alone:
            </p>} ko={<p>
                Gradient descent는 learning rate <M x="\eta > 0"/>으로 <M x="w \leftarrow w - \eta \nabla J(w)"/>를 반복한다. Hessian의 고윳값의 상한을 <M x="\Lambda"/>라 할 때 <M x="\eta < 2/\Lambda"/>이면,
                gradient가 0이 아닌 모든 step에서 목적함수가 감소한다. 이 명제의 증명과 수렴 속도는 <PageLink slug="optimization"/> 페이지에서 다룬다. Logistic regression에서는 앞의 정리에 의해 이 상한을 데이터만으로 계산할 수 있다.
            </p>}/>
            <Equation x="\Lambda = \frac{1}{4N} \lambda_{\max}\big(X^{\top} X\big) + \lambda, \qquad w_{t+1} = w_t - \eta \left( \frac{1}{N} X^{\top} \big(p_t - y\big) + \lambda w_t \right)" terms={[
                ["\\Lambda", t("new term: upper bound on the eigenvalues of the Hessian", "새로 추가된 항. Hessian의 고윳값의 상한")],
                ["\\lambda_{\\max}", t("largest eigenvalue", "가장 큰 고윳값")],
                ["\\lambda", t("weight decay coefficient, 0 for maximum likelihood", "weight decay 계수. maximum likelihood에서는 0")],
                ["\\eta", t("learning rate", "learning rate")],
                ["w_t", t("weights after t steps", "t step 이후의 weight")],
                ["p_t", t("vector of the N predicted probabilities at step t", "t step에서의 예측 확률 N개의 벡터")],
                ["X, y", t("inputs, one per row, and labels 0 or 1", "행마다 하나인 입력과 0 또는 1인 label")],
            ]}/>
            <T en={<p>
                The bound is attained at <M x="w = 0"/>, where every <M x="p(1 - p)"/> is 1/4. For a confident model the curvature is smaller and a larger step would be stable, which Newton's method exploits by multiplying the gradient by the
                inverse Hessian. Its cost of order <M x="d^3"/> per step excludes it for networks with many parameters.
            </p>} ko={<p>
                이 상한은 모든 <M x="p(1 - p)"/>가 1/4인 <M x="w = 0"/>에서 실제로 도달하는 값이다. 확률이 0 또는 1에 가까운 모델에서는 곡률이 더 작으므로 더 큰 step도 안정하다. Newton's method는 gradient에 Hessian의 역행렬을 곱하여 이 점을
                이용한다. 다만 step당 계산량이 <M x="d^3"/>에 비례하므로 파라미터가 많은 신경망에는 쓰기 어렵다.
            </p>}/>

            <Algorithm code={`def softmax_regression(X, labels, λ, tolerance):
    subtract the mean of each input, divide by its scale     # 1
    W ← 0                                                    # 2
    repeat:
        Z ← X Wᵀ                                             # 3
        P ← exp(Z − max of each row), normalized per row     # 4
        G ← (P − one_hot(labels))ᵀ X / N + λ W               # 5
        W ← W − η G
    until ‖G‖ < tolerance                                    # 6
    return W`} steps={[
                {
                    en: <>The statistics are computed on the training data and applied unchanged to new data. Inputs of very different scales increase the ratio of the largest to the smallest eigenvalue of <M x="X^{\top}X"/>, on which the number of steps depends.</>,
                    ko: <>통계량은 학습 데이터에서 계산하고 새로운 데이터에도 같은 값을 적용한다. 입력의 크기가 서로 크게 다르면 <M x="X^{\top}X"/>의 가장 큰 고윳값과 가장 작은 고윳값의 비가 커지고, 필요한 step 수가 늘어난다.</>,
                },
                {
                    en: "The objective is convex, so any initial value leads to the same minimum value. A network with hidden layers requires random initial weights instead.",
                    ko: "목적함수가 convex이므로 어떤 초깃값에서도 같은 최솟값에 도달한다. Hidden layer가 있는 신경망에서는 무작위 초깃값이 필요하다.",
                },
                {
                    en: "One matrix product with N d K multiplications. The gradient in line 5 costs the same.",
                    ko: "곱셈 N d K번의 행렬곱이다. 5의 gradient도 계산량이 같다.",
                },
                {
                    en: <>Subtracting the largest score does not change the probabilities and keeps every exponential in (0, 1]. Without it a score above 709 overflows in double precision. The loss is computed as −z<sub>y</sub> + max z + log Σ exp(z − max z), not as the logarithm of a probability that may have been rounded to 0.</>,
                    ko: <>가장 큰 score를 빼도 확률은 변하지 않으며, 지수 함수의 값은 모두 (0, 1] 안에 있다. 빼지 않으면 score가 709보다 클 때 double precision에서 overflow가 생긴다. Loss는 0으로 반올림되었을 수 있는 확률의 로그가 아니라 −z<sub>y</sub> + max z + log Σ exp(z − max z)로 계산한다.</>,
                },
                {
                    en: "The gradient derived above. The bias column is usually excluded from the decay, because the frequency of the classes should not be shrunk.",
                    ko: "앞에서 유도한 gradient이다. Class의 비율까지 줄이지 않도록 bias에는 보통 decay를 적용하지 않는다.",
                },
                {
                    en: "For a convex objective a small gradient indicates that the minimum is near. For separable data and λ = 0 the loop ends although no minimizer exists, and the result depends on the tolerance.",
                    ko: "Convex 목적함수에서는 gradient가 작으면 최소점에 가깝다. 데이터가 separable하고 λ = 0이면 최소점이 없는데도 반복이 끝나며, 결과는 tolerance에 따라 달라진다.",
                },
            ]}/>

            <h2>{t("Linear Separability and XOR", "Linear separability와 XOR")}</h2>
            <T en={<p>
                Two classes are predicted to be equally probable where <M x="(w_j - w_k)^{\top} x = 0"/>, which is a hyperplane. The set assigned to one class is an intersection of half-spaces and hence convex. Rosenblatt (1958) introduced the perceptron, a unit that
                compares a weighted sum with a threshold and is subject to the same restriction. The smallest example that violates it is the exclusive or (XOR).
            </p>} ko={<p>
                두 class의 예측 확률은 <M x="(w_j - w_k)^{\top} x = 0"/>에서 같으며, 이 집합은 hyperplane이다. 한 class로 분류되는 집합은 half-space의 교집합이므로 convex이다. Rosenblatt(1958)이 도입한 perceptron은 가중합을 threshold와 비교하는 unit이며
                같은 제한을 갖는다. 이 제한에 걸리는 가장 작은 예가 exclusive or(XOR)이다.
            </p>}/>
            <Theorem title={t("XOR is not linearly separable", "XOR은 linearly separable하지 않다")}>
                <T en={<p>
                    Let the points <M x="(0, 0)"/> and <M x="(1, 1)"/> have label 0, and <M x="(0, 1)"/> and <M x="(1, 0)"/> label 1. No affine function{" "}
                    <M x="f(x) = w^{\top} x + b"/> is positive on class 1 and negative on class 0. The logistic objective is minimized by <M x="w = 0, b = 0"/>, which predicts 1/2 everywhere.
                </p>} ko={<p>
                    점 <M x="(0, 0)"/>, <M x="(1, 1)"/>의 label이 0이고 <M x="(0, 1)"/>, <M x="(1, 0)"/>의 label이 1이라 하자. Class 1에서 양수이고 class 0에서 음수인 affine 함수{" "}
                    <M x="f(x) = w^{\top} x + b"/>는 존재하지 않는다. Logistic regression의 목적함수는 <M x="w = 0, b = 0"/>에서 최소이고, 이때 모든 점에서 예측 확률이 1/2이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Both classes have the midpoint <M x="(1/2, 1/2)"/>. For an affine function the value at a midpoint is the mean of the values at the ends, so{" "}
                    <M x="f(0,0) + f(1,1) = f(0,1) + f(1,0)"/>. The left side would have to be negative and the right side positive. At <M x="w = 0, b = 0"/> all residuals <M x="p - y"/> are <M x="\pm 1/2"/>. Their
                    sum is 0, and so is their sum weighted by <M x="x_1"/> or by <M x="x_2"/>, since each coordinate is 1 for one point of each class. The gradient is therefore 0, and by convexity the point is a global minimum with <M x="J = \log 2"/>.
                </p>} ko={<p>
                    두 class의 중점은 모두 <M x="(1/2, 1/2)"/>이다. Affine 함수에서 중점의 값은 양 끝의 값의 평균이므로 <M x="f(0,0) + f(1,1) = f(0,1) + f(1,0)"/>이다. 조건을 만족하려면 좌변은 음수, 우변은 양수여야
                    하므로 모순이다. <M x="w = 0, b = 0"/>에서 잔차 <M x="p - y"/>는 모두 <M x="\pm 1/2"/>이다. 잔차의 합은 0이고, 각 좌표는 class마다 한 점에서만 1이므로 <M x="x_1"/> 또는 <M x="x_2"/>로 가중한 합도 0이다.
                    따라서 gradient가 0이고, convexity에 의해 이 점은 global minimum이며 <M x="J = \log 2"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The restriction concerns linearity in the input, not in the weights. If the product <M x="x_1 x_2"/> is added as a third input, <M x="f(x) = x_1 + x_2 - 2 x_1 x_2 - \tfrac{1}{2}"/> has the values{" "}
                <M x="-\tfrac12, \tfrac12, \tfrac12, -\tfrac12"/> and separates XOR. All results of this page hold for a linear model on fixed features <M x="\phi(x)"/>, because they use only linearity in <M x="w"/>. The features must
                then be chosen by hand, and their number grows quickly: there are <M x="\binom{d + m}{m}"/> monomials of degree at most <M x="m"/> in <M x="d"/> inputs. The next page, <PageLink slug="mlp"/>, learns the features from the data.
            </p>} ko={<p>
                이 제한은 weight가 아니라 입력에 대한 선형성에서 나온다. 곱 <M x="x_1 x_2"/>를 세 번째 입력으로 추가하면 <M x="f(x) = x_1 + x_2 - 2 x_1 x_2 - \tfrac{1}{2}"/>의 값은 차례로{" "}
                <M x="-\tfrac12, \tfrac12, \tfrac12, -\tfrac12"/>이 되어 XOR을 분리한다. 이 페이지의 결과는 <M x="w"/>에 대한 선형성만 사용하므로 고정된 feature <M x="\phi(x)"/>에 대한 linear model에서도 모두
                성립한다. 그러나 feature를 사람이 정해야 하고 그 수가 빠르게 늘어난다. 입력이 <M x="d"/>개일 때 차수가 <M x="m"/> 이하인 단항식은 <M x="\binom{d + m}{m}"/>개이다. 다음 페이지 <PageLink slug="mlp"/>에서는 feature를
                데이터에서 학습한다.
            </p>}/>

            <h2>Demo</h2>
            <T en={<p>
                Figure 1 trains a logistic regression without bias, <M x="p = \sigma(w_1 x_1 + w_2 x_2)"/>, so that the objective is a function of two weights and can be drawn. The slider sets the product of the learning rate and the
                bound <M x="\Lambda"/>. Below 2 the objective cannot increase. For the overlapping classes the path ends at the same minimum from every initial point. For the separable classes the surface falls without a minimum until{" "}
                <M x="\lambda"/> is positive. For XOR the minimum is close to <M x="w = 0"/>.
            </p>} ko={<p>
                그림 1은 bias가 없는 logistic regression <M x="p = \sigma(w_1 x_1 + w_2 x_2)"/>를 학습한다. Bias를 두지 않은 것은 목적함수를 두 weight의 함수로 그리기 위해서이다. Slider는 learning rate와 상한{" "}
                <M x="\Lambda"/>의 곱을 정하며, 이 값이 2보다 작으면 목적함수는 증가하지 않는다. 겹치는 두 class에서는 어떤 초깃값에서도 경로가 같은 최소점에서 끝난다. Separable한 class에서는{" "}
                <M x="\lambda"/>가 양수가 아니면 최소점이 없고 곡면이 계속 낮아진다. XOR에서는 최소점이 <M x="w = 0"/> 부근에 있다.
            </p>}/>
            <LinearLab/>
            <table>
                <caption>{t("Table 2. The three data sets of Figure 1 (60 points, seed 1) after 1,000 steps from w = 0 with η = 1/Λ. J is given without the decay term", "표 2. 그림 1의 세 dataset(점 60개, seed 1)에서 w = 0에서 시작하여 η = 1/Λ로 1,000 step 학습한 결과. J는 decay 항을 제외한 값")}</caption>
                <thead><tr><th>dataset</th><th><M x="\lambda"/></th><th><M x="\Lambda"/></th><th><M x="J"/></th><th><M x="\lVert w \rVert"/></th><th>{t("accuracy (%)", "정확도(%)")}</th></tr></thead>
                <tbody>
                    <tr><th rowSpan={2}>{t("overlapping", "겹치는 두 class")}</th><td>0</td><td>0.611</td><td>0.2602</td><td>2.606</td><td>91.7</td></tr>
                    <tr><td>0.1</td><td>0.711</td><td>0.3234</td><td>1.202</td><td>91.7</td></tr>
                    <tr><th rowSpan={2}>separable</th><td>0</td><td>0.376</td><td>0.0021</td><td>9.054</td><td>100</td></tr>
                    <tr><td>0.1</td><td>0.476</td><td>0.1682</td><td>1.550</td><td>100</td></tr>
                    <tr><th rowSpan={2}>XOR</th><td>0</td><td>0.274</td><td>0.6931</td><td>0.022</td><td>50.0</td></tr>
                    <tr><td>0.1</td><td>0.374</td><td>0.6931</td><td>0.016</td><td>50.0</td></tr>
                </tbody>
            </table>
            <T en={<p>
                For the separable data without decay, <M x="\lVert w \rVert"/> is still increasing after 1,000 steps, so the value in the table is not an estimate of any parameter. The objective for XOR equals <M x="\log 2 = 0.6931"/> to four decimals. The
                accuracy of 50% is that of a constant prediction.
            </p>} ko={<p>
                Decay가 없는 separable 데이터에서는 1,000 step 이후에도 <M x="\lVert w \rVert"/>가 계속 증가하므로, 표의 값은 어떤 파라미터의 추정값도 아니다. XOR에서 목적함수의 값은 소수점 아래 네 자리까지{" "}
                <M x="\log 2 = 0.6931"/>과 같다. 정확도 50%는 상수로 예측한 결과와 같다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Linearity.</strong> A linear model cannot represent an interaction between inputs unless the corresponding feature is supplied, as XOR shows. More data do not remove this error.</li>
                <li><strong>Assumed noise.</strong> The squared error is optimal for Gaussian noise of constant variance. One target that is wrong by 100 standard deviations contributes as much to the sum of squares as 10,000 targets that are wrong by one. Gross errors call for the Laplace loss or for the removal of outliers.</li>
                <li><strong>Collinear inputs.</strong> If one column of <M x="X"/> is a linear combination of others, <M x="X^{\top}X"/> is singular and infinitely many weights attain the minimum. If this holds approximately, small changes of the targets cause large changes of the
                    weights. The condition number of <M x="X^{\top}X"/> is the square of that of <M x="X"/>, so numerical libraries solve the least squares problem by a QR or singular value decomposition of <M x="X"/> instead.</li>
                <li><strong>Meaning of the probabilities.</strong> The predicted probabilities are correct only if the model family contains the true distribution. Far from the training data, <M x="\sigma(w^{\top} x)"/> approaches 0 or 1 although no data support this confidence.</li>
            </ul>} ko={<ul>
                <li><strong>선형성.</strong> XOR의 예와 같이, 해당하는 feature를 주지 않으면 linear model은 입력 사이의 상호작용을 표현할 수 없다. 이 오차는 데이터를 늘려도 없어지지 않는다.</li>
                <li><strong>Noise에 대한 가정.</strong> Squared error는 분산이 일정한 Gaussian noise에서 최적이다. 표준편차의 100배만큼 틀린 target 하나는 표준편차만큼 틀린 target 10,000개와 같은 양을 제곱합에 더한다. 큰 오류가 있는 데이터에서는
                    Laplace 분포의 loss를 쓰거나 outlier를 제거해야 한다.</li>
                <li><strong>Collinear한 입력.</strong> <M x="X"/>의 한 열이 다른 열의 선형 결합이면 <M x="X^{\top}X"/>가 singular이고, 최솟값을 주는 weight가 무수히 많다. 이 관계가 근사적으로 성립하면 target이 조금만 바뀌어도 weight가 크게
                    바뀐다. <M x="X^{\top}X"/>의 condition number는 <M x="X"/>의 condition number의 제곱이므로, 수치 계산 library는 <M x="X"/>의 QR decomposition 또는 singular value decomposition으로 least squares 문제를 푼다.</li>
                <li><strong>확률의 의미.</strong> 모델이 실제 분포를 포함할 때만 예측 확률이 정확하다. 학습 데이터에서 먼 곳에서도 <M x="\sigma(w^{\top} x)"/>는 0 또는 1에 가까워지지만, 이를 뒷받침하는 데이터는 없다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/foundations/linear.py", code: python}, {path: "document/src/engine/linear.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>F. Rosenblatt, <a href="https://doi.org/10.1037/h0042519">The perceptron: A probabilistic model for information storage and organization in the brain</a>, Psychological Review, 1958.</li>
                <li>A. Albert, J. A. Anderson, <a href="https://doi.org/10.1093/biomet/71.1.1">On the existence of maximum likelihood estimates in logistic regression models</a>, Biometrika, 1984.</li>
                <li>D. Soudry, E. Hoffer, M. S. Nacson, S. Gunasekar, N. Srebro, <a href="https://arxiv.org/abs/1710.10345">The Implicit Bias of Gradient Descent on Separable Data</a>, Journal of Machine Learning Research, 2018.</li>
                <li>I. Goodfellow, Y. Bengio, A. Courville, <a href="https://www.deeplearningbook.org/">Deep Learning</a>, chapters 5 and 6, MIT Press, 2016.</li>
            </ul>
        </>
    )
}

export default LinearModels
