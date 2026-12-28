import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import GeneralizationLab from "../views/GeneralizationLab"
import python from "../../../python/ai/foundations/generalization.py?raw"
import typescript from "../engine/generalization.ts?raw"

const Generalization = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                Training reduces the error on the given examples, whereas a model is used on new inputs. This page analyzes the difference. It decomposes the expected error into bias and variance, derives how a penalty on
                the weights and the number of gradient steps change the two parts, and determines which of infinitely many exact fits gradient descent selects. The last result explains the peak of the test error at
                the point where a model can just fit its training set, and the decrease beyond it.
            </p>} ko={<p>
                학습은 주어진 example에서의 오차를 줄이지만, 모델은 새로운 입력에 사용한다. 이 페이지에서는 두 오차의 차이를 분석한다. 기대 오차를 bias와 variance로 분해하고, weight에 대한 penalty와 gradient step의
                수가 두 부분을 어떻게 바꾸는지 유도한다. 또 학습 데이터를 정확히 맞추는 무수히 많은 해 가운데 gradient descent가 어느 것을 선택하는지 밝힌다. 이 결과로부터 모델이 학습 데이터를 겨우 맞출 수 있는
                지점에서 테스트 오차가 최대가 되고, 그 이후 다시 감소하는 현상을 설명한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                A training set <M x="\mathcal{D}"/> contains <M x="n"/> independent pairs <M x="(x_i, y_i)"/> from an unknown distribution. Training on <M x="\mathcal{D}"/> yields the function <M x="\hat f"/>. Two errors must be distinguished:
            </p>} ko={<p>
                학습 set <M x="\mathcal{D}"/>는 알려지지 않은 분포에서 독립적으로 추출한 <M x="n"/>개의 쌍 <M x="(x_i, y_i)"/>로 이루어진다. <M x="\mathcal{D}"/>로 학습하여 얻은 함수를 <M x="\hat f"/>이라 하자. 두 가지
                오차를 구분해야 한다.
            </p>}/>
            <Equation x="R_{\text{train}} = \frac1n \sum_{i=1}^{n} \big(\hat f(x_i) - y_i\big)^2, \qquad R = \mathbb{E}_{x, y}\big[(\hat f(x) - y)^2\big]" terms={[
                ["R_{\\text{train}}", t("training error", "학습 오차")],
                ["R", t("new term: expected error on a new pair from the same distribution", "새로 추가된 항. 같은 분포에서 나온 새로운 쌍에 대한 기대 오차")],
                ["\\hat f", t("function obtained by training on the set 𝒟", "set 𝒟로 학습하여 얻은 함수")],
                ["x_i, y_i", t("input and target of training example i", "i번째 학습 example의 입력과 target")],
                ["n", t("number of training examples", "학습 example의 수")],
            ]}/>
            <T en={<p>
                The difference <M x="R - R_{\text{train}}"/> is the generalization gap. For a function chosen before the data are seen, the two errors agree in expectation. Training selects <M x="\hat f"/> because its error on{" "}
                <M x="\mathcal{D}"/> is small, so <M x="R_{\text{train}}"/> is usually too optimistic. A model overfits when it reduces the training error by adapting to properties of the particular sample and thereby
                increases <M x="R"/>. For this reason <M x="R"/> is estimated on a test set that was used neither for training nor for any decision. Choices such as the learning rate, the penalty or the number of steps are made on a
                separate validation set.
            </p>} ko={<p>
                두 값의 차 <M x="R - R_{\text{train}}"/>을 generalization gap이라고 한다. 데이터를 보기 전에 정한 함수라면 두 오차의 기댓값은 같다. 그러나 학습은 <M x="\mathcal{D}"/>에서 오차가 작다는 이유로{" "}
                <M x="\hat f"/>을 선택하므로, <M x="R_{\text{train}}"/>은 대개 <M x="R"/>보다 작다. 모델이 특정 sample의 성질에 맞추어 학습 오차를 줄이면서 <M x="R"/>이 커지는 현상을 overfitting이라고 한다. 따라서 <M x="R"/>은
                학습에도, 어떤 결정에도 사용하지 않은 test set으로 추정한다. Learning rate, penalty, step 수와 같은 선택은 별도의 validation set으로 한다.
            </p>}/>

            <h2>{t("Bias and Variance", "Bias와 variance")}</h2>
            <T en={<p>
                The training set is random, so <M x="\hat f"/> is random. Let <M x="y = f(x) + \varepsilon"/>, where the noise <M x="\varepsilon"/> has mean 0 and variance <M x="\sigma^2"/> and is independent of <M x="x"/> and <M x="\mathcal{D}"/>.
            </p>} ko={<p>
                학습 set이 무작위로 추출되므로 <M x="\hat f"/>도 확률 변수이다. <M x="y = f(x) + \varepsilon"/>이라 하고, noise <M x="\varepsilon"/>은 평균이 0, 분산이 <M x="\sigma^2"/>이며 <M x="x"/>,{" "}
                <M x="\mathcal{D}"/>와 독립이라 하자.
            </p>}/>
            <Theorem title={t("bias–variance decomposition", "bias–variance decomposition")}>
                <Equation x="\mathbb{E}_{\mathcal{D}, \varepsilon}\big[(\hat f(x) - y)^2\big] = \underbrace{\big(\mathbb{E}_{\mathcal{D}}[\hat f(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}_{\mathcal{D}}\big(\hat f(x)\big)}_{\text{variance}} + \sigma^2" terms={[
                    ["f", t("new term: true regression function", "새로 추가된 항. 실제 regression 함수")],
                    ["\\hat f", t("function obtained by training on the set 𝒟", "set 𝒟로 학습하여 얻은 함수")],
                    ["\\sigma^2", t("variance of the noise. No method can reduce this part", "noise의 분산. 어떤 방법으로도 줄일 수 없다")],
                    ["x, y", t("a new input and its target", "새로운 입력과 그 target")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Let <M x="m = \mathbb{E}_{\mathcal{D}}[\hat f(x)]"/> and write <M x="\hat f - y = (\hat f - m) + (m - f) - \varepsilon"/>. The first term has mean 0, the second is constant, and the third has mean 0 and is independent of the first. All mixed
                    products therefore vanish in expectation, and the three squares remain.
                </p>} ko={<p>
                    <M x="m = \mathbb{E}_{\mathcal{D}}[\hat f(x)]"/>이라 하고 <M x="\hat f - y = (\hat f - m) + (m - f) - \varepsilon"/>으로 쓴다. 첫째 항의 평균은 0이고, 둘째 항은 상수이며, 셋째 항은 평균이 0이고 첫째 항과
                    독립이다. 따라서 서로 다른 항의 곱은 기댓값이 모두 0이고 세 제곱만 남는다.
                </p>}/>
            </Proof>
            <Example title={t("shrinking a sample mean", "표본평균의 축소")}>
                <T en={<p>
                    A quantity <M x="\mu = 1"/> is estimated from <M x="n = 4"/> measurements with <M x="\sigma^2 = 4"/> by <M x="c\,\bar y"/>. The bias is <M x="(c - 1)\mu"/> and the variance is{" "}
                    <M x="c^2\sigma^2/n = c^2"/>. The unbiased choice <M x="c = 1"/> has the error 1. The derivative of <M x="(1 - c)^2 + c^2"/> vanishes at <M x="c = \tfrac12"/>, where the error is{" "}
                    <M x="\tfrac14 + \tfrac14 = \tfrac12"/>. In general <M x="c = \mu^2/(\mu^2 + \sigma^2/n)"/>. A biased estimate can thus be better, and the best amount of shrinkage decreases with the number of data.
                </p>} ko={<p>
                    <M x="\mu = 1"/>인 값을 <M x="\sigma^2 = 4"/>인 측정값 <M x="n = 4"/>개로 추정하며, 추정값으로 <M x="c\,\bar y"/>를 사용한다고 하자. Bias는 <M x="(c - 1)\mu"/>이고 variance는{" "}
                    <M x="c^2\sigma^2/n = c^2"/>이다. Bias가 없는 <M x="c = 1"/>의 오차는 1이다. <M x="(1 - c)^2 + c^2"/>의 도함수는 <M x="c = \tfrac12"/>에서 0이고 이때 오차는{" "}
                    <M x="\tfrac14 + \tfrac14 = \tfrac12"/>이다. 일반적으로 최적값은 <M x="c = \mu^2/(\mu^2 + \sigma^2/n)"/>이다. 즉 bias가 있는 추정이 더 나을 수 있으며, 데이터가 많을수록 최적의 축소량은 작아진다.
                </p>}/>
            </Example>
            <T en={<p>
                Regularization denotes modifications of training that aim to reduce <M x="R"/> rather than <M x="R_{\text{train}}"/>. In the terms of the theorem, they accept a bias in exchange for a smaller variance.
            </p>} ko={<p>
                Regularization은 <M x="R_{\text{train}}"/>이 아니라 <M x="R"/>을 줄이기 위해 학습을 수정하는 방법을 말한다. 위 정리의 관점에서는 bias를 허용하는 대신 variance를 줄이는 것이다.
            </p>}/>

            <h2>{t("Weight Decay as a Prior", "Prior로서의 weight decay")}</h2>
            <T en={<p>
                The remaining analysis uses a model that is linear in its parameters, <M x="\hat f(x) = w^{\top}\varphi(x)"/> with <M x="p"/> fixed features <M x="\varphi(x)"/>. A network whose hidden layers are not trained has this form, and all quantities have closed expressions. The
                rows of the matrix <M x="\Phi \in \mathbb{R}^{n \times p}"/> are the features of the training inputs. Ridge regression (Hoerl &amp; Kennard, 1970) minimizes
            </p>} ko={<p>
                이하에서는 파라미터에 대해 선형인 모델 <M x="\hat f(x) = w^{\top}\varphi(x)"/>를 사용하며, feature <M x="\varphi(x)"/>는 <M x="p"/>개이고 고정되어 있다. Hidden layer를 학습하지 않는 신경망이 이러한 형태이며, 필요한 값을
                모두 식으로 구할 수 있다. 행렬 <M x="\Phi \in \mathbb{R}^{n \times p}"/>의 각 행은 학습 입력의 feature이다. Ridge regression(Hoerl &amp; Kennard, 1970)은 다음 값을 최소화한다.
            </p>}/>
            <Equation x="\tfrac12 \lVert \Phi w - y \rVert^2 + \tfrac{\lambda}{2} \lVert w \rVert^2, \qquad \hat w_\lambda = (\Phi^{\top}\Phi + \lambda I)^{-1} \Phi^{\top} y" terms={[
                ["\\Phi", t("new term: feature matrix, one row per training example", "새로 추가된 항. feature 행렬. 행 하나가 학습 example 하나이다")],
                ["w", t("weights of the p features", "feature p개의 weight")],
                ["y", t("vector of the n training targets", "학습 target n개의 벡터")],
                ["\\lambda", t("new term: ridge penalty, λ ≥ 0", "새로 추가된 항. ridge penalty. λ ≥ 0")],
                ["\\hat w_\\lambda", t("minimizer, unique for λ > 0", "최솟점. λ > 0이면 유일하다")],
            ]}/>
            <Theorem title={t("ridge regression as maximum a posteriori estimation", "maximum a posteriori estimation으로서의 ridge regression")}>
                <T en={<p>
                    Let <M x="y \mid w \sim \mathcal{N}(\Phi w, \sigma^2 I)"/> and let the prior be <M x="w \sim \mathcal{N}(0, \tau^2 I)"/>. The posterior density of <M x="w"/> is largest at{" "}
                    <M x="\hat w_\lambda"/> with <M x="\lambda = \sigma^2/\tau^2"/>.
                </p>} ko={<p>
                    <M x="y \mid w \sim \mathcal{N}(\Phi w, \sigma^2 I)"/>이고 prior가 <M x="w \sim \mathcal{N}(0, \tau^2 I)"/>이라 하자. <M x="w"/>의 posterior density는 <M x="\lambda = \sigma^2/\tau^2"/>일 때의{" "}
                    <M x="\hat w_\lambda"/>에서 최대이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    By Bayes&apos; theorem, the negative logarithm of the posterior density is <M x="\tfrac{1}{2\sigma^2}\lVert \Phi w - y \rVert^2 + \tfrac{1}{2\tau^2}\lVert w \rVert^2"/> plus a constant. Multiplication by <M x="\sigma^2"/> gives the ridge
                    objective with <M x="\lambda = \sigma^2/\tau^2"/>. Its gradient <M x="\Phi^{\top}(\Phi w - y) + \lambda w"/> vanishes at <M x="\hat w_\lambda"/>, and the Hessian{" "}
                    <M x="\Phi^{\top}\Phi + \lambda I"/> is positive definite.
                </p>} ko={<p>
                    Bayes 정리에 의해 posterior density에 음의 로그를 취한 값은 <M x="\tfrac{1}{2\sigma^2}\lVert \Phi w - y \rVert^2 + \tfrac{1}{2\tau^2}\lVert w \rVert^2"/>에 상수를 더한 것이다. <M x="\sigma^2"/>을 곱하면{" "}
                    <M x="\lambda = \sigma^2/\tau^2"/>인 ridge 목적함수가 된다. Gradient <M x="\Phi^{\top}(\Phi w - y) + \lambda w"/>는 <M x="\hat w_\lambda"/>에서 0이고, Hessian{" "}
                    <M x="\Phi^{\top}\Phi + \lambda I"/>는 positive definite이다.
                </p>}/>
            </Proof>
            <T en={<p>
                More noise and a narrower prior require a larger penalty. For an objective that is the mean over the examples, the same solution corresponds to the weight decay coefficient <M x="\lambda/n"/>. The page{" "}
                <PageLink slug="optimization"/> explains why this equivalence holds for SGD but not for Adam. The effect of the penalty is visible in the singular value decomposition{" "}
                <M x="\Phi = \sum_k s_k u_k v_k^{\top}"/>:
            </p>} ko={<p>
                Noise가 크거나 prior의 폭이 좁을수록 penalty가 커진다. 목적함수가 example에 대한 평균이면 weight decay 계수 <M x="\lambda/n"/>이 같은 해를 준다. 이 대응이 SGD에서는 성립하고 Adam에서는 성립하지 않는 이유는{" "}
                <PageLink slug="optimization"/> 페이지에서 설명한다. Penalty의 효과는 singular value decomposition <M x="\Phi = \sum_k s_k u_k v_k^{\top}"/>에서 드러난다.
            </p>}/>
            <Equation x="\hat w = \sum_{k} \frac{f_k}{s_k}\, (u_k^{\top} y)\, v_k, \qquad f_k = \frac{s_k^2}{s_k^2 + \lambda}" terms={[
                ["s_k, u_k, v_k", t("positive singular values and singular vectors of Φ", "Φ의 양의 singular value와 singular vector")],
                ["f_k", t("new term: filter factor, the share of direction k that is kept, between 0 and 1", "새로 추가된 항. filter factor. 방향 k에서 유지되는 비율. 0과 1 사이의 값")],
                ["\\hat w", t("solution", "해")],
                ["\\lambda", t("ridge penalty", "ridge penalty")],
                ["y", t("training targets", "학습 target")],
            ]}/>
            <T en={<p>
                Noise in <M x="y"/> enters <M x="\hat w"/> with the factor <M x="f_k/s_k"/>. Without a penalty this is <M x="1/s_k"/>, which is large for small singular values. The penalty limits it to{" "}
                <M x="s_k/(s_k^2 + \lambda) \le 1/(2\sqrt\lambda)"/> and removes mainly the directions with <M x="s_k^2 \ll \lambda"/>, which the data determine poorly. The sum <M x="\sum_k f_k"/> is the effective number of parameters.
            </p>} ko={<p>
                <M x="y"/>에 있는 noise는 <M x="f_k/s_k"/>가 곱해져 <M x="\hat w"/>에 들어간다. Penalty가 없으면 이 값은 <M x="1/s_k"/>이므로 singular value가 작을수록 크다. Penalty가 있으면{" "}
                <M x="s_k/(s_k^2 + \lambda) \le 1/(2\sqrt\lambda)"/>로 제한되고, 데이터가 잘 결정하지 못하는 방향, 즉 <M x="s_k^2 \ll \lambda"/>인 방향이 주로 제거된다. 합 <M x="\sum_k f_k"/>를 effective number of parameters라고
                한다.
            </p>}/>

            <h2>{t("The Solution Selected by Gradient Descent", "Gradient descent가 선택하는 해")}</h2>
            <T en={<p>
                If <M x="p > n"/>, the equation <M x="\Phi w = y"/> generally has infinitely many solutions with training error 0. The objective does not distinguish them, but the algorithm does.
            </p>} ko={<p>
                <M x="p > n"/>이면 일반적으로 <M x="\Phi w = y"/>의 해가 무수히 많고, 모두 학습 오차가 0이다. 목적함수는 이들을 구별하지 못하지만, 어느 해에 도달하는지는 알고리즘이 정한다.
            </p>}/>
            <Theorem title={t("gradient descent on least squares", "least squares에 대한 gradient descent")}>
                <T en={<p>
                    Let gradient descent on <M x="\tfrac12 \lVert \Phi w - y \rVert^2"/> start at <M x="w_0 = 0"/> with <M x="0 < \eta < 2/s_{\max}^2"/>. After <M x="t"/> steps the iterate has the filter factors{" "}
                    <M x="f_k = 1 - (1 - \eta s_k^2)^t"/>. The limit is the minimizer with the smallest norm.
                </p>} ko={<p>
                    <M x="\tfrac12 \lVert \Phi w - y \rVert^2"/>에 대한 gradient descent를 <M x="w_0 = 0"/>에서 <M x="0 < \eta < 2/s_{\max}^2"/>으로 시작하자. <M x="t"/> step 이후의 filter factor는{" "}
                    <M x="f_k = 1 - (1 - \eta s_k^2)^t"/>이고, 극한은 최솟점 가운데 norm이 가장 작은 것이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<>
                    <p>
                        The gradient <M x="\Phi^{\top}(\Phi w - y)"/> lies in the span of the <M x="v_k"/>, so <M x="w_t = \sum_k c_k v_k"/> for all <M x="t"/>. The coefficients satisfy{" "}
                        <M x="c_k \leftarrow (1 - \eta s_k^2)\, c_k + \eta s_k u_k^{\top} y"/> with the fixed point <M x="u_k^{\top}y/s_k"/>. From <M x="c_k = 0"/> follows{" "}
                        <M x="c_k = (1 - (1 - \eta s_k^2)^t)\, u_k^{\top} y/s_k"/>. Because <M x="|1 - \eta s_k^2| < 1"/>, every factor tends to 1.
                    </p>
                    <p>
                        Every minimizer is the limit <M x="w_\infty"/> plus a vector <M x="h"/> with <M x="\Phi h = 0"/>. Such an <M x="h"/> is orthogonal to all <M x="v_k"/> and therefore to <M x="w_\infty"/>. Hence{" "}
                        <M x="\lVert w_\infty + h \rVert^2 = \lVert w_\infty \rVert^2 + \lVert h \rVert^2"/>, which is smallest only for <M x="h = 0"/>.
                    </p>
                </>} ko={<>
                    <p>
                        Gradient <M x="\Phi^{\top}(\Phi w - y)"/>는 <M x="v_k"/>들의 span에 있으므로 모든 <M x="t"/>에서 <M x="w_t = \sum_k c_k v_k"/>이다. 계수는{" "}
                        <M x="c_k \leftarrow (1 - \eta s_k^2)\, c_k + \eta s_k u_k^{\top} y"/>를 만족하고 고정점은 <M x="u_k^{\top}y/s_k"/>이다. <M x="c_k = 0"/>에서 시작하면{" "}
                        <M x="c_k = (1 - (1 - \eta s_k^2)^t)\, u_k^{\top} y/s_k"/>이다. <M x="|1 - \eta s_k^2| < 1"/>이므로 모든 filter factor가 1로 수렴한다.
                    </p>
                    <p>
                        모든 최솟점은 극한 <M x="w_\infty"/>에 <M x="\Phi h = 0"/>인 벡터 <M x="h"/>를 더한 것이다. 이러한 <M x="h"/>는 모든 <M x="v_k"/>와 직교하므로 <M x="w_\infty"/>와도 직교한다. 따라서{" "}
                        <M x="\lVert w_\infty + h \rVert^2 = \lVert w_\infty \rVert^2 + \lVert h \rVert^2"/>이고, 이 값은 <M x="h = 0"/>일 때만 최소이다.
                    </p>
                </>}/>
            </Proof>
            <Example title={t("one equation, two unknowns", "식 하나와 미지수 두 개")}>
                <T en={<p>
                    For the single example <M x="w_1 + 2w_2 = 5"/> the gradient is <M x="(w_1 + 2w_2 - 5)(1, 2)"/>. Starting at 0, all iterates are multiples of <M x="(1, 2)"/>, so the limit is <M x="(1, 2)"/> with{" "}
                    <M x="\lVert w \rVert^2 = 5"/>. The solution <M x="(5, 0)"/> has the squared norm 25. With <M x="\eta = 0.1"/> and <M x="s^2 = 5"/>, the factor is <M x="1 - 0.5^t"/>, and the iterates are{" "}
                    <M x="(0.5, 1)"/>, <M x="(0.75, 1.5)"/>, <M x="(0.875, 1.75)"/>.
                </p>} ko={<p>
                    Example이 하나이고 식이 <M x="w_1 + 2w_2 = 5"/>이면 gradient는 <M x="(w_1 + 2w_2 - 5)(1, 2)"/>이다. 0에서 시작하면 모든 <M x="w_t"/>가 <M x="(1, 2)"/>의 배수이므로 극한은 <M x="(1, 2)"/>이고{" "}
                    <M x="\lVert w \rVert^2 = 5"/>이다. 다른 해 <M x="(5, 0)"/>에서는 norm의 제곱이 25이다. <M x="\eta = 0.1"/>이면 <M x="s^2 = 5"/>이므로 filter factor는 <M x="1 - 0.5^t"/>이고, <M x="w_t"/>는 차례로{" "}
                    <M x="(0.5, 1)"/>, <M x="(0.75, 1.5)"/>, <M x="(0.875, 1.75)"/>이다.
                </p>}/>
            </Example>
            <T en={<p>
                Early stopping ends training when the error on the validation set no longer decreases. By the theorem it is a filter like the ridge penalty. For small singular values, the factors are approximately <M x="\eta t s_k^2"/> and{" "}
                <M x="s_k^2/\lambda"/>, so <M x="t"/> steps act like a penalty of about <M x="1/(\eta t)"/>. Both are smooth, increasing functions of <M x="s_k"/>, but they are not equal.
            </p>} ko={<p>
                Early stopping은 validation set에서의 오차가 더 이상 감소하지 않을 때 학습을 끝내는 방법이다. 위 정리에 따르면 이 방법도 ridge penalty와 같이 filter로 작용한다. 작은 singular value에서 두 filter factor는 각각 약{" "}
                <M x="\eta t s_k^2"/>과 <M x="s_k^2/\lambda"/>이므로, <M x="t"/> step은 약 <M x="1/(\eta t)"/>의 penalty에 해당한다. 두 filter 모두 <M x="s_k"/>에 대해 증가하는 함수이지만 같지는 않다.
            </p>}/>

            <h2>Double Descent</h2>
            <T en={<p>
                According to the decomposition alone, one would expect the error to grow with the number of parameters after some optimum. Belkin et al. (2019) observed that it decreases again once the model can fit all training examples. A
                linear model with Gaussian features shows the reason in closed form.
            </p>} ko={<p>
                위의 분해만 보면 파라미터 수가 어떤 최적값을 넘은 뒤에는 오차가 계속 커질 것으로 예상할 수 있다. Belkin et al.(2019)은 모델이 모든 학습 example을 맞출 수 있게 된 뒤에 오차가 다시 감소하는 현상을 관찰했다. Feature가
                Gaussian 분포를 따르는 선형 모델에서는 그 이유를 식으로 구할 수 있다.
            </p>}/>
            <Theorem title={t("risk of the minimum-norm solution; Hastie et al., 2022", "minimum-norm 해의 risk, Hastie et al., 2022")}>
                <T en={<p>
                    Let the entries of <M x="\Phi"/> be independent standard Gaussian variables, <M x="y = \Phi w + \varepsilon"/> with noise of variance <M x="\sigma^2"/>, and let <M x="\hat w"/> be the least squares solution of smallest norm. A new input has the
                    same distribution. The expected excess error <M x="r = \mathbb{E}\lVert \hat w - w \rVert^2"/> is
                </p>} ko={<p>
                    <M x="\Phi"/>의 원소가 독립인 표준 Gaussian 변수이고 <M x="y = \Phi w + \varepsilon"/>이며 noise의 분산이 <M x="\sigma^2"/>이라 하자. <M x="\hat w"/>은 norm이 가장 작은 least squares 해이고, 새로운 입력도 같은 분포를
                    따른다. <M x="\sigma^2"/>을 제외한 기대 오차 <M x="r = \mathbb{E}\lVert \hat w - w \rVert^2"/>은 다음과 같다.
                </p>}/>
                <Equation x="r = \begin{cases} \sigma^2\, \dfrac{p}{n - p - 1} & p < n - 1 \\[8pt] \lVert w \rVert^2 \Big(1 - \dfrac{n}{p}\Big) + \sigma^2\, \dfrac{n}{p - n - 1} & p > n + 1 \end{cases}" terms={[
                    ["r", t("new term: expected excess error of a new input, without the noise of its target", "새로 추가된 항. 새로운 입력에서의 기대 오차 중 target의 noise를 제외한 부분")],
                    ["p", t("number of features", "feature의 수")],
                    ["n", t("number of training examples", "학습 example의 수")],
                    ["w", t("true weights", "실제 weight")],
                    ["\\sigma^2", t("variance of the noise", "noise의 분산")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<>
                    <p>
                        <strong>Case <M x="p < n - 1"/>.</strong> <M x="\hat w - w = (\Phi^{\top}\Phi)^{-1}\Phi^{\top}\varepsilon"/>, so <M x="r = \sigma^2\, \mathbb{E}\operatorname{tr}(\Phi^{\top}\Phi)^{-1}"/>. The <M x="j"/>-th diagonal entry of the inverse is{" "}
                        <M x="1/d_j^2"/>, where <M x="d_j"/> is the distance of column <M x="j"/> from the span of the other <M x="p - 1"/> columns. This distance is the norm of the projection of a standard Gaussian vector on a space of dimension{" "}
                        <M x="k = n - p + 1"/>, so <M x="d_j^2 \sim \chi^2_k"/>. The density of <M x="\chi^2_k"/> is proportional to <M x="u^{k/2 - 1} e^{-u/2}"/>, and integration gives <M x="\mathbb{E}[1/\chi^2_k] = 1/(k - 2)"/> for{" "}
                        <M x="k > 2"/>. The sum over <M x="p"/> entries is <M x="p/(n - p - 1)"/>.
                    </p>
                    <p>
                        <strong>Case <M x="p > n + 1"/>.</strong> <M x="\hat w = Pw + \Phi^{\top}(\Phi\Phi^{\top})^{-1}\varepsilon"/>, where <M x="P"/> is the projection on the row space of <M x="\Phi"/>. The two parts of the error,{" "}
                        <M x="(P - I)w"/> and the noise part, are orthogonal. The row space is a uniformly distributed subspace of dimension <M x="n"/>, so <M x="\mathbb{E}\lVert (I - P)w \rVert^2 = (1 - n/p)\lVert w \rVert^2"/>. The noise part is{" "}
                        <M x="\sigma^2\, \mathbb{E}\operatorname{tr}(\Phi\Phi^{\top})^{-1}"/>, which follows from the first case with <M x="n"/> and <M x="p"/> exchanged.
                    </p>
                </>} ko={<>
                    <p>
                        <strong><M x="p < n - 1"/>인 경우.</strong> <M x="\hat w - w = (\Phi^{\top}\Phi)^{-1}\Phi^{\top}\varepsilon"/>이므로 <M x="r = \sigma^2\, \mathbb{E}\operatorname{tr}(\Phi^{\top}\Phi)^{-1}"/>이다. 역행렬의{" "}
                        <M x="j"/>번째 대각 원소는 <M x="1/d_j^2"/>이며, <M x="d_j"/>는 <M x="j"/>번째 열과 나머지 <M x="p - 1"/>개 열의 span 사이의 거리이다. 이 거리는 표준 Gaussian 벡터를 차원이 <M x="k = n - p + 1"/>인 공간에 투영한 것의
                        norm이므로 <M x="d_j^2 \sim \chi^2_k"/>이다. <M x="\chi^2_k"/>의 밀도는 <M x="u^{k/2 - 1} e^{-u/2}"/>에 비례하므로, 적분하면 <M x="k > 2"/>에서 <M x="\mathbb{E}[1/\chi^2_k] = 1/(k - 2)"/>이다. 원소 <M x="p"/>개를 더하면{" "}
                        <M x="p/(n - p - 1)"/>이다.
                    </p>
                    <p>
                        <strong><M x="p > n + 1"/>인 경우.</strong> <M x="P"/>를 <M x="\Phi"/>의 row space로의 투영이라 하면 <M x="\hat w = Pw + \Phi^{\top}(\Phi\Phi^{\top})^{-1}\varepsilon"/>이다. 오차의 두 부분인 <M x="(P - I)w"/>와 noise에
                        의한 부분은 서로 직교한다. Row space는 균등하게 분포하는 <M x="n"/>차원 부분공간이므로 <M x="\mathbb{E}\lVert (I - P)w \rVert^2 = (1 - n/p)\lVert w \rVert^2"/>이다. Noise에 의한 부분은{" "}
                        <M x="\sigma^2\, \mathbb{E}\operatorname{tr}(\Phi\Phi^{\top})^{-1}"/>이며, 첫째 경우에서 <M x="n"/>과 <M x="p"/>를 바꾸면 얻어진다.
                    </p>
                </>}/>
            </Proof>
            <table>
                <caption>{t("Table 1. Expected excess error for n = 20, ‖w‖ = σ = 1: formula and mean over 40,000 simulated training sets", "표 1. n = 20, ‖w‖ = σ = 1일 때의 r. 식의 값과 시뮬레이션한 학습 set 40,000개의 평균")}</caption>
                <thead><tr><th><M x="p"/></th><th>10</th><th>15</th><th>40</th><th>100</th></tr></thead>
                <tbody>
                    <tr><th>{t("formula", "식")}</th><td>1.111</td><td>3.750</td><td>1.553</td><td>1.053</td></tr>
                    <tr><th>{t("simulation", "시뮬레이션")}</th><td>1.108</td><td>3.725</td><td>1.553</td><td>1.053</td></tr>
                </tbody>
            </table>
            <T en={<p>
                At <M x="p \approx n"/> there is exactly one interpolating solution, or barely more than one, and the smallest singular value of <M x="\Phi"/> is close to 0. The noise is then amplified by <M x="1/s_{\min}"/>, and the error diverges. This point is the interpolation threshold.
                For larger <M x="p"/> the noise is spread over more directions, the minimum-norm solution has a smaller norm, and the variance decreases again. The peak is a property of the unregularized
                solution. Nakkiran et al. (2021) show for this model that with the optimal ridge penalty the error does not increase with <M x="n"/> or <M x="p"/>.
            </p>} ko={<p>
                <M x="p \approx n"/>이면 데이터를 정확히 맞추는 해가 하나이거나 거의 하나로 제한되고, <M x="\Phi"/>의 가장 작은 singular value가 0에 가깝다. 이때 noise가 <M x="1/s_{\min}"/>배로 증폭되어 오차가 발산한다. 이 지점을 interpolation
                threshold라고 한다. <M x="p"/>가 더 커지면 noise가 더 많은 방향으로 나뉘고 minimum-norm 해의 norm이 작아져 variance가 다시 감소한다. 이 최댓값은 regularization이 없는 해에서 나타난다. Nakkiran et al.(2021)은 이
                모델에서 최적의 ridge penalty를 사용하면 <M x="n"/>이나 <M x="p"/>가 커져도 오차가 증가하지 않음을 보였다.
            </p>}/>

            <h2>Dropout</h2>
            <T en={<p>
                Dropout (Srivastava et al., 2014) sets each activation to 0 with probability <M x="q"/> during training and divides the others by <M x="1 - q"/>. The expectation is{" "}
                <M x="(1 - q) \cdot a/(1 - q) + q \cdot 0 = a"/>, so the full network can be used at test time without a change of scale. In a linear model the average effect can be computed.
            </p>} ko={<p>
                Dropout(Srivastava et al., 2014)은 학습할 때 각 activation을 확률 <M x="q"/>로 0으로 만들고, 나머지를 <M x="1 - q"/>로 나눈다. 기댓값이 <M x="(1 - q) \cdot a/(1 - q) + q \cdot 0 = a"/>이므로 테스트할 때 크기를 바꾸지 않고 전체
                신경망을 사용할 수 있다. 선형 모델에서는 평균적인 효과를 계산할 수 있다.
            </p>}/>
            <Theorem title={t("dropout on the inputs of linear regression", "linear regression의 입력에 적용한 dropout")}>
                <T en={<p>
                    Let <M x="\tilde\Phi_{ij} = \Phi_{ij} m_{ij}/(1 - q)"/> with independent <M x="m_{ij}"/> that are 0 with probability <M x="q"/> and 1 otherwise. Then{" "}
                    <M x="\mathbb{E}\lVert \tilde\Phi w - y \rVert^2 = \lVert \Phi w - y \rVert^2 + \frac{q}{1 - q} \sum_j w_j^2 \sum_i \Phi_{ij}^2"/>.
                </p>} ko={<p>
                    <M x="m_{ij}"/>가 서로 독립이고 확률 <M x="q"/>로 0, 나머지 확률로 1이라 하자. <M x="\tilde\Phi_{ij} = \Phi_{ij} m_{ij}/(1 - q)"/>이면{" "}
                    <M x="\mathbb{E}\lVert \tilde\Phi w - y \rVert^2 = \lVert \Phi w - y \rVert^2 + \frac{q}{1 - q} \sum_j w_j^2 \sum_i \Phi_{ij}^2"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The expectation of the square of a variable is the square of its mean plus its variance. The mean of the residual <M x="i"/> is <M x="\sum_j \Phi_{ij} w_j - y_i"/>. The variance of <M x="m/(1 - q)"/> is{" "}
                    <M x="q(1 - q)/(1 - q)^2 = q/(1 - q)"/>, and the variances of the independent terms add.
                </p>} ko={<p>
                    확률 변수의 제곱의 기댓값은 평균의 제곱과 분산의 합이다. <M x="i"/>번째 잔차의 평균은 <M x="\sum_j \Phi_{ij} w_j - y_i"/>이다. <M x="m/(1 - q)"/>의 분산은{" "}
                    <M x="q(1 - q)/(1 - q)^2 = q/(1 - q)"/>이고, 독립인 항의 분산은 더해진다.
                </p>}/>
            </Proof>
            <T en={<p>
                Dropout is thus a ridge penalty in which each weight is scaled by the size of its feature. For generalized linear models, Wager et al. (2013) derive an analogous penalty by a second-order approximation. In a network with several layers there is no such closed form.
            </p>} ko={<p>
                즉 dropout은 weight마다 해당 feature의 크기를 반영하는 ridge penalty이다. Wager et al.(2013)은 generalized linear model에서 이차 근사로 이에 해당하는 penalty를 유도했다. Layer가 여러 개인 신경망에서는 이러한 식을 얻을 수 없다.
            </p>}/>

            <h2>Data Augmentation</h2>
            <T en={<p>
                Data augmentation applies transformations that preserve the target to the training inputs: small translations of an image, or noise on a sensor reading. It adds information that the model family does not contain. The simplest transformation is again a penalty. If
                independent noise of mean 0 and variance <M x="\nu^2"/> is added to every feature, the calculation of the previous proof gives{" "}
                <M x="\mathbb{E}\lVert (\Phi + \Xi) w - y \rVert^2 = \lVert \Phi w - y \rVert^2 + n\nu^2 \lVert w \rVert^2"/>, which is ridge regression with <M x="\lambda = n\nu^2"/>. Bishop (1995) extends this to nonlinear models, for which small input noise acts as a
                penalty on the derivative of the function.
            </p>} ko={<p>
                Data augmentation은 target을 바꾸지 않는 변환을 학습 입력에 적용한다. 이미지를 조금 평행이동하거나 센서 값에 noise를 더하는 것이 그 예이다. 이를 통해 모델의 구조에 들어 있지 않은 정보를 추가한다. 가장 단순한 변환은 역시 penalty에
                해당한다. 모든 feature에 평균이 0이고 분산이 <M x="\nu^2"/>인 독립 noise를 더하면, 앞의 증명과 같은 계산으로{" "}
                <M x="\mathbb{E}\lVert (\Phi + \Xi) w - y \rVert^2 = \lVert \Phi w - y \rVert^2 + n\nu^2 \lVert w \rVert^2"/>이 된다. 이는 <M x="\lambda = n\nu^2"/>인 ridge regression이다. Bishop(1995)은 이 결과를 비선형 모델로 확장했으며, 이때 작은 입력
                noise는 함수의 도함수에 대한 penalty로 작용한다.
            </p>}/>

            <Algorithm code={`def fit_ridge(Φ, y, Φ_val, y_val, penalties):
    U, s, V ← singular value decomposition of Φ   # 1
    c ← Uᵀ y
    A ← Φ_val V
    best ← ∞
    for λ in penalties:
        f ← s² / (s² + λ)                          # 2
        e ← mean((A (f · c / s) - y_val)²)         # 3
        if e < best: best, λ* ← e, λ
    return V (s² / (s² + λ*) · c / s), λ*           # 4`} steps={[
                {en: <><M x="O(np\min(n, p))"/> operations, once for all penalties. Only singular values above a relative tolerance are kept, here <M x="10^{-10} s_{\max}"/>.</>,
                    ko: <>연산 수는 <M x="O(np\min(n, p))"/>이며 모든 penalty에 대해 한 번만 계산한다. 상대적인 허용 오차보다 큰 singular value만 유지한다. 여기에서는 <M x="10^{-10} s_{\max}"/>이다.</>},
                {en: <><M x="\lambda = 0"/> gives the minimum-norm solution. The factor of early stopping can be used in its place.</>,
                    ko: <><M x="\lambda = 0"/>이면 minimum-norm 해가 된다. 이 자리에 early stopping의 filter factor를 사용할 수도 있다.</>},
                {en: <>The validation examples must not be contained in <M x="\Phi"/>. The training error always selects the smallest penalty.</>,
                    ko: <>Validation example은 <M x="\Phi"/>에 포함되지 않아야 한다. 학습 오차를 기준으로 삼으면 항상 가장 작은 penalty가 선택된다.</>},
                {en: <>The error of the selected model is then measured on a separate test set. The value <M x="e"/> of the best candidate is too small, because it was selected as a minimum.</>,
                    ko: <>선택한 모델의 오차는 별도의 test set에서 측정한다. 가장 좋은 후보의 <M x="e"/>는 여러 값 중 최솟값으로 선택된 것이므로 실제 오차보다 작은 경향이 있다.</>},
            ]}/>
            <T en={<p>
                Forming <M x="\Phi^{\top}\Phi"/> squares the condition number. Near the interpolation threshold, where <M x="s_{\min}"/> is small, the solution of the normal equations loses its accuracy, so the decomposition is applied to <M x="\Phi"/> itself.
            </p>} ko={<p>
                <M x="\Phi^{\top}\Phi"/>를 계산하면 condition number가 제곱된다. <M x="s_{\min}"/>이 작은 interpolation threshold 근처에서는 normal equation의 해가 부정확해지므로 <M x="\Phi"/>를 직접 분해한다.
            </p>}/>

            <h2>Demo</h2>
            <T en={<p>
                The model predicts the torque that gravity exerts on the shoulder of a two-link arm from its two joint angles. The features are <M x="p"/> ReLU units with fixed random weights, <M x="\varphi_j(x) = \max(u_j^{\top}x + c_j, 0)/\sqrt p"/>, and only the output weights
                are determined, from 30 noisy measurements. Move <M x="p"/> through the threshold, then select ridge and repeat.
            </p>} ko={<p>
                모델은 2-link arm의 두 관절 각도로부터 어깨에 걸리는 중력 torque를 예측한다. Feature는 weight를 무작위로 정해 고정한 ReLU unit <M x="p"/>개, 즉 <M x="\varphi_j(x) = \max(u_j^{\top}x + c_j, 0)/\sqrt p"/>이며, noise가 있는 측정값
                30개로 출력 weight만 구한다. <M x="p"/>를 threshold의 양쪽으로 움직여 본 뒤, ridge를 선택하고 같은 과정을 반복한다.
            </p>}/>
            <GeneralizationLab/>
            <table>
                <caption>{t("Table 2. Median training and test error over 20 training sets of 30 examples with noise σ = 0.1. Squared errors relative to the largest torque, the test error on 400 poses without noise", "표 2. Noise가 σ = 0.1인 example 30개로 이루어진 학습 set 20개에서 구한 학습 오차와 테스트 오차의 median. 오차는 가장 큰 torque를 1로 둔 값의 제곱이며, 테스트 오차는 noise가 없는 자세 400개에서 구했다")}</caption>
                <thead>
                    <tr><th rowSpan={2}><M x="p"/></th><th colSpan={2}><M x="\lambda = 0"/></th><th colSpan={2}><M x="\lambda = 0.01"/></th></tr>
                    <tr>{["a", "b"].flatMap((k) => [<th key={`${k}1`}>{t("training", "학습")}</th>, <th key={`${k}2`}>test</th>])}</tr>
                </thead>
                <tbody>
                    {[["6", "0.19", "0.28", "0.20", "0.27"], ["10", "0.049", "0.12", "0.057", "0.080"], ["14", "0.022", "0.068", "0.037", "0.061"], ["20", "0.0066", "0.10", "0.021", "0.037"],
                        ["30", "0.0013", "3.9", "0.013", "0.027"], ["34", "< 10⁻¹⁰", "13", "0.011", "0.027"], ["40", "< 10⁻¹⁰", "0.82", "0.011", "0.024"], ["60", "< 10⁻¹⁰", "0.14", "0.0086", "0.021"], ["400", "< 10⁻¹⁰", "0.049", "0.0063", "0.019"],
                    ].map(([p, ...cells]) => <tr key={p}><th>{p}</th>{cells.map((v, i) => <td key={i}>{v}</td>)}</tr>)}
                </tbody>
            </table>
            <T en={<p>
                Without a penalty, the test error has a minimum near <M x="p = 14"/>, a peak near <M x="p = 34"/> and then falls below the first minimum. The peak lies slightly above <M x="n = 30"/>, because two to three of the random units are 0 for all training inputs. The rank of{" "}
                <M x="\Phi"/> reaches 30 at <M x="p \approx 34"/>. With <M x="\lambda = 0.01"/> the error decreases over the whole range. Table 3 decomposes the error at <M x="p = 30"/>.
            </p>} ko={<p>
                Penalty가 없으면 테스트 오차는 <M x="p = 14"/> 근처에서 한 번 최소가 되고 <M x="p = 34"/> 근처에서 최대가 된 뒤, 첫 번째 최솟값보다 더 작아진다. 최대인 지점이 <M x="n = 30"/>보다 조금 큰 이유는 무작위로 정한 unit 가운데 두세 개가
                모든 학습 입력에서 0이기 때문이다. <M x="\Phi"/>의 rank는 <M x="p \approx 34"/>에서 30이 된다. <M x="\lambda = 0.01"/>이면 전체 범위에서 오차가 감소한다. 표 3은 <M x="p = 30"/>에서 오차를 분해한 결과이다.
            </p>}/>
            <table>
                <caption>{t("Table 3. Squared bias and variance for p = 30, averaged over 400 test poses, from 20 training sets with separate random features. Gradient descent uses the learning rate 1/s²max", "표 3. p = 30에서 테스트 자세 400개에 대해 평균한 bias의 제곱과 variance. 학습 set 20개를 사용하고, 학습 set마다 random feature를 따로 추출했다. Gradient descent의 learning rate는 1/s²max이다")}</caption>
                <thead><tr><th/><th>bias²</th><th>variance</th><th>{t("sum", "합")}</th></tr></thead>
                <tbody>
                    {[["λ = 10⁻⁵", "0.013", "0.126", "0.139"], ["λ = 10⁻³", "0.010", "0.024", "0.034"], ["λ = 10⁻²", "0.013", "0.015", "0.028"], ["λ = 10⁻¹", "0.042", "0.021", "0.063"], ["λ = 1", "0.21", "0.029", "0.24"],
                    ].map(([k, ...v]) => <tr key={k}><th>{k}</th>{v.map((x, i) => <td key={i}>{x}</td>)}</tr>)}
                    {[["10", "0.27", "0.034", "0.31"], ["100", "0.058", "0.035", "0.093"], ["1000", "0.014", "0.015", "0.029"], ["10⁴", "0.011", "0.023", "0.034"], ["10⁵", "0.010", "0.042", "0.052"],
                    ].map(([k, ...v]) => <tr key={k}><th>{k} {t("steps", "step")}</th>{v.map((x, i) => <td key={i}>{x}</td>)}</tr>)}
                </tbody>
            </table>
            <T en={<p>
                A larger penalty and fewer steps increase the bias and at first reduce the variance. The best penalty and the best number of steps give nearly the same error, 0.028 and 0.029. The variance does not decrease monotonically here. Besides the
                noise it contains the random choice of the poses and of the features, so it does not approach 0 for the penalties shown.
            </p>} ko={<p>
                Penalty가 커지거나 step이 적어지면 bias는 커지고 variance는 처음에는 작아진다. 가장 좋은 penalty와 가장 좋은 step 수의 오차는 0.028과 0.029로 거의 같다. 여기에서는 variance가 단조롭게 감소하지 않는다. 이 variance에는
                noise뿐 아니라 자세와 feature를 무작위로 정한 데서 오는 부분도 포함되므로, 표에 있는 penalty의 범위에서는 0에 가까워지지 않는다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Same distribution.</strong> All statements refer to new inputs from the distribution of the training data. If an arm is trained without a load and then carries one, neither a test set without the load nor any regularization on this page reveals the error.</li>
                <li><strong>Independent examples.</strong> Consecutive samples of one robot trajectory are nearly equal. If they are divided at random into training and test set, the test error is far too small. Whole trajectories must be assigned to one of the sets.</li>
                <li><strong>Number of parameters.</strong> Zhang et al. (2017) trained image networks to zero training error on random labels. The same networks generalize on correct labels, so the size of the model family alone does not explain generalization. The minimum-norm result
                    explains it for linear models. For networks with trained hidden layers, the implicit effect of the optimizer is understood only in special cases.</li>
                <li><strong>Second descent.</strong> That the error falls below the first minimum is not guaranteed. In the Gaussian model of the theorem, for example, <M x="r"/> approaches{" "}
                    <M x="\lVert w \rVert^2"/> for large <M x="p"/>, the error of the function that always predicts 0.</li>
                <li><strong>Repeated use of the validation set.</strong> Each comparison of models adapts the choice to the validation set. After many comparisons its error is no longer an estimate of <M x="R"/>.</li>
            </ul>} ko={<ul>
                <li><strong>같은 분포.</strong> 모든 결과는 학습 데이터와 같은 분포에서 나온 새로운 입력에 대한 것이다. 물체를 들지 않은 arm으로 학습한 모델을 물체를 든 arm에 사용하면 오차가 커지지만, 물체가 없는 test set으로는 이를 알 수 없고 이 페이지의
                    regularization으로도 해결되지 않는다.</li>
                <li><strong>독립인 example.</strong> 로봇 trajectory 하나에서 연속한 sample은 거의 같다. 이를 무작위로 학습 set과 test set에 나누면 테스트 오차가 실제보다 훨씬 작게 나온다. Trajectory 전체를 한쪽 set에만 넣어야 한다.</li>
                <li><strong>파라미터의 수.</strong> Zhang et al.(2017)은 이미지 신경망이 무작위 label에서도 학습 오차 0에 도달함을 보였다. 같은 신경망이 올바른 label에서는 새로운 데이터에도 잘 맞으므로, 모델이 표현할 수 있는 함수의 범위만으로는 generalization을
                    설명할 수 없다. 선형 모델에서는 minimum-norm 결과가 이를 설명한다. Hidden layer를 학습하는 신경망에서 optimizer의 이러한 효과는 특수한 경우에만 밝혀져 있다.</li>
                <li><strong>두 번째 감소.</strong> 오차가 첫 번째 최솟값보다 작아진다는 보장은 없다. 예를 들어 위 정리의 Gaussian 모델에서 <M x="p"/>가 매우 커지면 <M x="r"/>은 <M x="\lVert w \rVert^2"/>, 즉 항상 0을 예측하는 함수의 오차에 가까워진다.</li>
                <li><strong>Validation set의 반복 사용.</strong> 모델을 비교할 때마다 선택이 validation set에 맞추어진다. 비교를 많이 한 뒤에는 validation 오차를 <M x="R"/>의 추정값으로 볼 수 없다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/foundations/generalization.py", code: python}, {path: "document/src/engine/generalization.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>A. E. Hoerl, R. W. Kennard, <a href="https://doi.org/10.1080/00401706.1970.10488634">Ridge Regression: Biased Estimation for Nonorthogonal Problems</a>, Technometrics, 1970.</li>
                <li>S. Geman, E. Bienenstock, R. Doursat, <a href="https://doi.org/10.1162/neco.1992.4.1.1">Neural Networks and the Bias/Variance Dilemma</a>, Neural Computation, 1992.</li>
                <li>C. M. Bishop, <a href="https://doi.org/10.1162/neco.1995.7.1.108">Training with Noise is Equivalent to Tikhonov Regularization</a>, Neural Computation, 1995.</li>
                <li>S. Wager, S. Wang, P. Liang, <a href="https://arxiv.org/abs/1307.1493">Dropout Training as Adaptive Regularization</a>, NIPS, 2013.</li>
                <li>N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov, <a href="https://jmlr.org/papers/v15/srivastava14a.html">Dropout: A Simple Way to Prevent Neural Networks from Overfitting</a>, Journal of Machine Learning Research, 2014.</li>
                <li>C. Zhang, S. Bengio, M. Hardt, B. Recht, O. Vinyals, <a href="https://arxiv.org/abs/1611.03530">Understanding deep learning requires rethinking generalization</a>, ICLR, 2017.</li>
                <li>M. Belkin, D. Hsu, S. Ma, S. Mandal, <a href="https://doi.org/10.1073/pnas.1903070116">Reconciling modern machine-learning practice and the classical bias–variance trade-off</a>, PNAS, 2019.</li>
                <li>P. Nakkiran, P. Venkat, S. Kakade, T. Ma, <a href="https://arxiv.org/abs/2003.01897">Optimal Regularization Can Mitigate Double Descent</a>, ICLR, 2021.</li>
                <li>T. Hastie, A. Montanari, S. Rosset, R. J. Tibshirani, <a href="https://doi.org/10.1214/21-AOS2133">Surprises in High-Dimensional Ridgeless Least Squares Interpolation</a>, Annals of Statistics, 2022.</li>
            </ul>
        </>
    )
}

export default Generalization
