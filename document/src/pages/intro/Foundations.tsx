import {T, useTr} from "../../i18n"
import {Equation, M} from "../../ui/math"
import PageTable from "../../ui/PageTable"

const Foundations = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A neural network is a function with adjustable parameters. Learning selects the parameters from examples by minimizing a measure of error. This section develops the parts that every later model on the site shares: the loss and its origin in probability, the layer, the computation of derivatives, the optimizer, the conditions under which deep networks can be trained, and the error on data that was not used for training. Linear algebra, elementary probability and the chain rule are assumed.
            </p>} ko={<p>
                신경망은 조정 가능한 파라미터를 갖는 함수이다. 학습은 오차의 척도를 최소화하여 예제로부터 파라미터를 정하는 과정이다. 이 대분류에서는 이후의 모든 모델이 공유하는 요소를 다룬다. Loss와 그 확률적 근거, layer, 미분의 계산, optimizer, 깊은 신경망을 학습할 수 있는 조건, 학습에 사용하지 않은 데이터에서의 오차이다. 선형대수, 기초 확률, chain rule을 안다고 가정한다.
            </p>}/>

            <h2>{t("Supervised Learning", "Supervised learning")}</h2>
            <T en={<p>
                Pairs of an input and a target are given and are assumed to be independent samples of one unknown distribution. A family of functions <M x="f_\theta"/> and a loss are chosen, and the parameters minimize the mean loss over the given pairs:
            </p>} ko={<p>
                입력과 target의 쌍이 주어지고, 이 쌍들은 알려지지 않은 하나의 분포에서 독립적으로 추출된 sample이라고 가정한다. 함수의 집합 <M x="f_\theta"/>와 loss를 정한 뒤, 주어진 쌍에 대한 평균 loss를 최소화하는 파라미터를 구한다.
            </p>}/>
            <Equation x="\hat\theta \in \operatorname*{arg\,min}_\theta \; J(\theta), \qquad J(\theta) = \frac{1}{N} \sum_{n=1}^{N} L\big(f_\theta(x^{(n)}),\, y^{(n)}\big)" terms={[
                ["x^{(n)}, y^{(n)}", t("input and target of example n", "n번째 example의 입력과 target")],
                ["N", t("number of training examples", "학습 example의 수")],
                ["f_\\theta", t("function computed by the model with parameters θ", "파라미터가 θ인 모델이 계산하는 함수")],
                ["L", t("loss of one example", "example 하나의 loss")],
                ["J", t("training objective, the mean loss", "학습 목적함수. 평균 loss")],
                ["\\hat\\theta", t("parameters selected by training", "학습으로 정한 파라미터")],
            ]}/>
            <T en={<>
                <p>Four questions follow from this formulation, and each page of the section answers one or two of them.</p>
                <ul>
                    <li><strong>Loss.</strong> Which <M x="L"/> corresponds to an assumption about the data? Maximum likelihood gives the squared error for Gaussian noise and the cross-entropy for class labels.</li>
                    <li><strong>Family of functions.</strong> Which relations can <M x="f_\theta"/> represent? A linear model separates two classes only by a hyperplane. Hidden layers remove this restriction.</li>
                    <li><strong>Minimization.</strong> How is <M x="\nabla J"/> computed at a cost that does not grow with the number of parameters times the cost of the network, and how is it used when <M x="J"/> is not convex and the network has many layers?</li>
                    <li><strong>Generalization.</strong> The quantity of interest is the expected loss on new samples, whereas <M x="J"/> is measured on the training examples. When do the two agree?</li>
                </ul>
            </>} ko={<>
                <p>이 정식화에서 네 가지 질문이 나오며, 각 페이지는 그중 하나 또는 둘에 답한다.</p>
                <ul>
                    <li><strong>Loss.</strong> 데이터에 대한 가정에는 어떤 <M x="L"/>이 대응하는가? Maximum likelihood를 적용하면 Gaussian noise에서는 squared error를, class label에서는 cross-entropy를 얻는다.</li>
                    <li><strong>함수의 집합.</strong> <M x="f_\theta"/>는 어떤 관계를 표현할 수 있는가? Linear model은 두 class를 hyperplane으로만 나눈다. Hidden layer를 두면 이 제한이 없어진다.</li>
                    <li><strong>최소화.</strong> 파라미터마다 신경망을 다시 계산하지 않고 <M x="\nabla J"/>를 구하는 방법은 무엇이며, <M x="J"/>가 convex가 아니고 layer가 많을 때 이를 어떻게 사용하는가?</li>
                    <li><strong>Generalization.</strong> 줄이려는 값은 새로운 sample에서의 기대 loss이지만 <M x="J"/>는 학습 example에서 측정한다. 두 값은 언제 일치하는가?</li>
                </ul>
            </>}/>

            <PageTable section="foundations" questions={{
                "linear-models": {en: "Which loss follows from a probabilistic assumption, and what can a linear model represent?", ko: "확률적 가정에서 어떤 loss가 나오며, linear model은 무엇을 표현할 수 있는가?"},
                "mlp": {en: "Which functions can a network with hidden layers represent, and what does depth add to width?", ko: "Hidden layer가 있는 신경망은 어떤 함수를 표현하며, depth는 width에 무엇을 더하는가?"},
                "backpropagation": {en: "How are all derivatives of a loss computed at the cost of a few evaluations?", ko: "Loss의 모든 미분을 함수 몇 번을 계산하는 비용으로 어떻게 구하는가?"},
                "optimization": {en: "How fast do gradient steps reduce the loss, and how does each optimizer choose the step?", ko: "Gradient step은 loss를 얼마나 빨리 줄이며, 각 optimizer는 step을 어떻게 정하는가?"},
                "normalization": {en: "What keeps activations and gradients at a usable size in a deep network?", ko: "깊은 신경망에서 activation과 gradient의 크기를 적절하게 유지하는 것은 무엇인가?"},
                "generalization": {en: "When does a small training error imply a small error on new data?", ko: "학습 오차가 작으면 새로운 데이터의 오차도 작은 것은 어떤 경우인가?"},
            }}/>
        </>
    )
}

export default Foundations
