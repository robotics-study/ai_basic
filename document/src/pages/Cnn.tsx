import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import {Definition, Example, Proof, Theorem} from "../ui/Statement"
import CnnLab from "../views/CnnLab"
import python from "../../../python/ai/vision/cnn.py?raw"
import typescript from "../engine/cnn.ts?raw"

const Cnn = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A convolutional neural network (CNN) is a feedforward network in which at least one layer computes a discrete
                convolution instead of a general matrix product (LeCun et al., 1998). This page defines the neuron, the layer and the
                loss, derives gradient descent and backpropagation, and then specialises them to convolution and pooling. The results are
                applied to a network with 9,098 parameters trained on MNIST, which attains an accuracy of 98.4% on the 10,000 test
                images. Linear algebra and the chain rule are assumed. No knowledge of neural networks is assumed.
            </p>} ko={<p>
                CNN(convolutional neural network)은 하나 이상의 layer에서 일반적인 행렬곱 대신 이산 convolution을 계산하는 feedforward
                신경망이다(LeCun et al., 1998). 이 페이지에서는 neuron, layer, loss를 정의하고 gradient descent와 backpropagation을 유도한
                뒤, 이를 convolution과 pooling에 적용한다. 결과는 MNIST로 학습한 파라미터 9,098개의 신경망에서 확인하며, 이 신경망의 정확도는
                테스트 이미지 10,000장에서 98.4%이다. 선형대수와 chain rule을 안다고 가정하고, 신경망에 대한 지식은 가정하지 않는다.
            </p>}/>

            <h2>{t("Image Classification", "Image classification")}</h2>
            <T en={<>
                <p>
                    A greyscale image of 28×28 pixels is a vector <M x="x \in \mathbb{R}^{784}"/>. A data set of <M x="N"/> pairs{" "}
                    <M x="(x^{(n)}, y^{(n)})"/> is given, where <M x="y^{(n)} \in \{0, \dots, 9\}"/> is the label, the digit shown in the image.
                    The pairs are assumed to be independent samples of one unknown distribution. The task is to find a function that assigns the correct
                    label to a new image drawn from the same distribution.
                </p>
                <p>
                    No explicit rule from pixel values to digits is known. The function is therefore chosen from a family{" "}
                    <M x="f_\theta"/> with adjustable parameters <M x="\theta"/>. Learning means the selection of <M x="\theta"/> by minimising a
                    measure of error on the given pairs. Three choices define the method: the family of functions, the measure of error, and
                    the procedure of minimisation. The next four sections treat them in this order.
                </p>
            </>} ko={<>
                <p>
                    28×28 픽셀의 grayscale 이미지는 벡터 <M x="x \in \mathbb{R}^{784}"/>이다. <M x="N"/>개의 쌍{" "}
                    <M x="(x^{(n)}, y^{(n)})"/>으로 이루어진 dataset이 주어진다. <M x="y^{(n)} \in \{0, \dots, 9\}"/>은 이미지에 적힌 숫자를
                    나타내는 label이다. 모든 쌍은 알려지지 않은 하나의 분포에서 독립적으로 추출된 sample이라고 가정한다. 구하려는 것은 같은
                    분포에서 새로 추출한 이미지에 올바른 label을 부여하는 함수이다.
                </p>
                <p>
                    픽셀 값에서 숫자를 정하는 명시적인 규칙은 알려져 있지 않다. 따라서 조정 가능한 파라미터 <M x="\theta"/>를 갖는 함수의 집합{" "}
                    <M x="f_\theta"/>를 정하고 그 안에서 함수를 고른다. 주어진 쌍에 대한 오차를 최소화하여 <M x="\theta"/>를 정하는 과정을
                    학습이라고 한다. 함수의 집합, 오차의 척도, 최소화 절차가 방법을 결정하며, 이어지는 네 절에서 이 순서로 다룬다.
                </p>
            </>}/>

            <h2>{t("Neurons, Layers and Activation Functions", "Neuron, layer, activation function")}</h2>
            <T en={<p>
                A neuron, also called a unit, computes a weighted sum of its inputs, adds a constant, and applies a scalar function. A fully
                connected layer consists of neurons that all read the same input vector. In matrix form, layer <M x="l"/> computes
            </p>} ko={<p>
                Neuron(unit이라고도 한다)은 입력의 가중합에 상수를 더한 뒤 스칼라 함수를 적용한다. Fully connected layer는 같은 입력 벡터를 읽는
                neuron들로 이루어진다. <M x="l"/>번째 layer의 계산을 행렬로 쓰면 다음과 같다.
            </p>}/>
            <Equation x="z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = \varphi\big(z^{(l)}\big), \qquad a^{(0)} = x" terms={[
                ["x", t("input of the network", "신경망의 입력")],
                ["a^{(l)}", t("activations of layer l, a vector with one component per neuron", "l번째 layer의 activation. neuron마다 한 성분을 갖는 벡터")],
                ["z^{(l)}", t("weighted sums of layer l before the scalar function is applied", "스칼라 함수를 적용하기 전 l번째 layer의 가중합")],
                ["W^{(l)}", t("weights. Row i contains the weights of neuron i", "weight. i번째 행이 i번째 neuron의 weight이다")],
                ["b^{(l)}", t("biases, one per neuron", "bias. neuron마다 하나")],
                ["\\varphi", t("activation function, applied to each component", "activation function. 성분마다 적용한다")],
            ]}/>
            <T en={<>
                <p>
                    Row <M x="i"/> of the equation is one neuron. Its weighted sum is an affine function of the input, so the
                    condition <M x="z_i = 0"/> defines a hyperplane, the weights are its normal vector, and the bias determines its offset from the
                    origin. A network is a composition of such layers. Layers between the input and the output are called hidden layers.
                </p>
                <p>
                    The activation function must be nonlinear. If <M x="\varphi"/> is the identity, two layers give{" "}
                    <M x="W^{(2)}(W^{(1)}x + b^{(1)}) + b^{(2)} = (W^{(2)}W^{(1)})\,x + (W^{(2)}b^{(1)} + b^{(2)})"/>, which is a single
                    affine layer. Additional layers would then add parameters but no new functions. The network on this page uses the
                    rectified linear unit (ReLU). Table 1 compares it with two functions that appear on later pages.
                </p>
            </>} ko={<>
                <p>
                    식의 <M x="i"/>번째 행이 neuron 하나이다. 가중합은 입력에 대한 affine 함수이므로 조건 <M x="z_i = 0"/>은 hyperplane을
                    정의한다. Weight는 이 hyperplane의 법선 벡터이고 bias는 원점에서 떨어진 정도를 정한다. 신경망은 이러한 layer의 합성이다. 입력과
                    출력 사이에 있는 layer를 hidden layer라고 한다.
                </p>
                <p>
                    Activation function은 비선형이어야 한다. <M x="\varphi"/>가 항등 함수이면 두 layer의 합성은{" "}
                    <M x="W^{(2)}(W^{(1)}x + b^{(1)}) + b^{(2)} = (W^{(2)}W^{(1)})\,x + (W^{(2)}b^{(1)} + b^{(2)})"/>이 되어 affine layer
                    하나와 같다. 이 경우 layer를 추가하면 파라미터만 늘고 표현할 수 있는 함수는 늘지 않는다. 이 페이지의 신경망은 ReLU(rectified
                    linear unit)를 사용한다. 표 1은 이를 뒤의 페이지에 나오는 두 함수와 비교한 것이다.
                </p>
            </>}/>
            <table>
                <caption>{t("Table 1. Activation functions and their derivatives", "표 1. Activation function과 그 미분")}</caption>
                <thead><tr><th>{t("name", "이름")}</th><th><M x="\varphi(z)"/></th><th>{t("range", "치역")}</th><th><M x="\varphi'(z)"/></th><th><M x="\max \varphi'"/></th></tr></thead>
                <tbody>
                    <tr><th>ReLU</th><td><M x="\max(0, z)"/></td><td><M x="[0, \infty)"/></td><td><M x="\mathbb{1}[z > 0]"/></td><td>1</td></tr>
                    <tr><th>logistic sigmoid</th><td><M x="\sigma(z) = 1/(1 + e^{-z})"/></td><td><M x="(0, 1)"/></td><td><M x="\sigma(z)(1 - \sigma(z))"/></td><td>1/4</td></tr>
                    <tr><th>tanh</th><td><M x="\tanh z"/></td><td><M x="(-1, 1)"/></td><td><M x="1 - \tanh^2 z"/></td><td>1</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The derivative of the sigmoid and of tanh tends to 0 as <M x="|z|"/> grows. This behaviour is called saturation, and it reduces the
                gradients derived below. ReLU does not saturate for <M x="z > 0"/>, but its derivative is 0 for <M x="z < 0"/>. A unit
                whose weighted sum is negative for every training image therefore receives no gradient and is not changed by training. At{" "}
                <M x="z = 0"/> ReLU is not differentiable, and implementations use the value 0.
            </p>} ko={<p>
                Sigmoid와 tanh의 미분은 <M x="|z|"/>가 커지면 0에 가까워진다. 이 현상을 saturation이라고 하며, 뒤에서 유도하는 gradient를 작게 만든다.
                ReLU는 <M x="z > 0"/>에서 saturation이 없지만 <M x="z < 0"/>에서 미분이 0이다. 따라서 모든 학습 이미지에서 가중합이 음수인 unit은
                gradient를 받지 못하며 학습으로 바뀌지 않는다. <M x="z = 0"/>에서는 미분이 존재하지 않으므로 구현에서는 0을 사용한다.
            </p>}/>

            <h2>{t("Softmax and Cross-Entropy", "Softmax와 cross-entropy")}</h2>
            <T en={<p>
                The last layer has one neuron per class and no activation function. Its outputs <M x="z_1, \dots, z_K"/> are called scores or logits.
                They are arbitrary real numbers. The softmax function converts them into a probability distribution, and the loss of one image is the negative
                logarithm of the probability assigned to its label:
            </p>} ko={<p>
                마지막 layer는 class마다 neuron 하나를 가지며 activation function을 적용하지 않는다. 출력 <M x="z_1, \dots, z_K"/>를 score 또는
                logit이라 하고, 값은 임의의 실수이다. Softmax 함수는 score를 확률 분포로 바꾼다. 이미지 한 장의 loss는 label에 부여된 확률의 로그에
                음의 부호를 붙인 값이다.
            </p>}/>
            <Equation x="p_j = \frac{e^{z_j}}{\sum_{i=1}^{K} e^{z_i}}, \qquad L = -\log p_y = -z_y + \log \sum_{i=1}^{K} e^{z_i}" terms={[
                ["z_j", t("score of class j", "class j의 score")],
                ["p_j", t("predicted probability of class j", "class j의 예측 확률")],
                ["K", t("number of classes, 10 on this page", "class의 수. 이 페이지에서는 10")],
                ["i", t("summation index over the classes", "class에 대한 합의 index")],
                ["y", t("label of the image", "이미지의 label")],
                ["L", t("loss of the image, called the cross-entropy", "이미지의 loss. cross-entropy라고 한다")],
            ]}/>
            <T en={<>
                <p>
                    The probabilities are positive and sum to 1. Adding a constant to all scores multiplies the numerator and the denominator by the same
                    factor and leaves <M x="p"/> unchanged. Implementations subtract the largest score first, so that no exponential
                    overflows. The predicted class is the one with the largest score, since the softmax preserves the order.
                </p>
                <p>
                    The loss follows from maximum likelihood. The model assigns probability <M x="\prod_n p_{y^{(n)}}(x^{(n)})"/> to the
                    labels of independent samples. Maximising this product is equivalent to minimising its negative logarithm, which
                    is the sum of the losses of the images. Division by <M x="N"/> gives the mean cross-entropy, the training objective.
                    The loss is 0 only if <M x="p_y = 1"/>. For the uniform prediction it equals <M x="\log 10 = 2.303"/>,
                    and it grows without bound as <M x="p_y \to 0"/>.
                </p>
            </>} ko={<>
                <p>
                    확률은 모두 양수이며 합이 1이다. 모든 score에 같은 상수를 더하면 분자와 분모에 같은 인자가 곱해지므로 <M x="p"/>는 변하지
                    않는다. 구현에서는 지수 함수의 overflow를 막기 위해 가장 큰 score를 먼저 뺀다. Softmax는 순서를 보존하므로 예측 class는 score가 가장
                    큰 class이다.
                </p>
                <p>
                    이 loss는 maximum likelihood에서 나온다. 독립인 sample들의 label에 모델이 부여하는 확률은{" "}
                    <M x="\prod_n p_{y^{(n)}}(x^{(n)})"/>이다. 이 곱을 최대화하는 것은 음의 로그를 최소화하는 것과 같고, 음의 로그는 이미지별 loss의
                    합이다. 이를 <M x="N"/>으로 나눈 평균 cross-entropy가 학습 목적함수이다. Loss는 <M x="p_y = 1"/>일 때만 0이다. 균등한
                    예측에서는 <M x="\log 10 = 2.303"/>이고, <M x="p_y \to 0"/>이면 한없이 커진다.
                </p>
            </>}/>
            <T en={<p>The derivative with respect to the scores follows from the second form of the loss:</p>}
               ko={<p>Score에 대한 미분은 loss의 두 번째 형태에서 얻는다.</p>}/>
            <Equation x="\frac{\partial L}{\partial z_j} = -\mathbb{1}[j = y] + \frac{e^{z_j}}{\sum_i e^{z_i}} = p_j - \mathbb{1}[j = y]" terms={[
                ["\\mathbb{1}[j = y]", t("indicator, 1 if j = y and 0 otherwise", "indicator function. j = y이면 1, 그렇지 않으면 0")],
                ["p_j", t("predicted probability of class j", "class j의 예측 확률")],
                ["z_j", t("score of class j", "class j의 score")],
                ["y", t("label", "label")],
                ["L", t("cross-entropy loss of one image", "이미지 한 장의 cross-entropy loss")],
            ]}/>
            <T en={<p>
                The derivative is the difference between the predicted distribution and the one-hot distribution of the label. It is negative
                for the correct class, positive for all others, and its components sum to 0. Its magnitude does not vanish when the prediction is
                confidently wrong, in contrast to a squared error applied after a saturating function.
            </p>} ko={<p>
                이 미분은 예측 분포와 label의 one-hot 분포의 차이이다. 정답 class에서 음수, 나머지 class에서 양수이고 성분의 합은 0이다. 잘못된
                class에 큰 확률을 부여한 경우에도 크기가 0에 가까워지지 않는다. Saturation이 있는 함수의 출력에 squared error를 적용하면 이 성질이
                성립하지 않는다.
            </p>}/>

            <h2>Gradient Descent</h2>
            <T en={<p>
                Let <M x="J(\theta)"/> be the mean loss over the training images. It has no closed-form minimiser, so the
                parameters are improved iteratively. A first-order expansion gives{" "}
                <M x="J(\theta + d) \approx J(\theta) + \nabla J(\theta)^{\top} d"/>. By the Cauchy–Schwarz inequality, among all <M x="d"/> of a fixed
                length the linear term is smallest when <M x="d"/> points along <M x="-\nabla J(\theta)"/>. Gradient descent takes a step in this
                direction:
            </p>} ko={<p>
                <M x="J(\theta)"/>를 학습 이미지에 대한 평균 loss라 하자. 최솟값을 주는 <M x="\theta"/>를 닫힌 식으로 구할 수 없으므로 파라미터를
                반복적으로 개선한다. 일차 전개에서 <M x="J(\theta + d) \approx J(\theta) + \nabla J(\theta)^{\top} d"/>이다. Cauchy–Schwarz
                부등식에 의해, 길이가 같은 <M x="d"/> 가운데 <M x="-\nabla J(\theta)"/> 방향일 때 일차항이 가장 작다. Gradient descent는 이
                방향으로 이동한다.
            </p>}/>
            <Equation x="\theta_{t+1} = \theta_t - \eta\, g_t, \qquad g_t = \frac{1}{B} \sum_{n \in \mathcal{B}_t} \nabla_\theta L\big(\theta_t;\, x^{(n)}, y^{(n)}\big)" terms={[
                ["\\theta_t", t("all weights and biases after t steps", "t step 이후의 모든 weight와 bias")],
                ["\\eta", t("learning rate, a positive number", "learning rate. 양수")],
                ["g_t", t("gradient estimated from the batch", "batch로 추정한 gradient")],
                ["\\mathcal{B}_t", t("batch: indices of B randomly selected training images", "batch. 무작위로 고른 학습 이미지 B장의 index")],
                ["B", t("batch size", "batch size")],
                ["L", t("loss of one image", "이미지 한 장의 loss")],
            ]}/>
            <T en={<p>
                If the batch contains all <M x="N"/> images, <M x="g_t"/> is the exact gradient of <M x="J"/>. With a uniformly random
                batch, its expectation is the exact gradient, by linearity of the expectation, and the cost per step falls from{" "}
                <M x="N"/> to <M x="B"/> images. This variant is stochastic gradient descent (SGD). One pass over the data is called an epoch. The
                effect of the learning rate can be stated precisely when the gradient does not change too quickly.
            </p>} ko={<p>
                Batch가 이미지 <M x="N"/>장을 모두 포함하면 <M x="g_t"/>는 <M x="J"/>의 정확한 gradient이다. Batch를 균등하게 무작위로 고르면
                기댓값의 선형성에 의해 <M x="g_t"/>의 기댓값이 정확한 gradient와 같고, step당 계산량은 이미지 <M x="N"/>장에서{" "}
                <M x="B"/>장으로 줄어든다. 이 방법을 stochastic gradient descent(SGD)라 한다. 데이터 전체를 한 번 사용하는 과정을 epoch이라고
                한다. Gradient의 변화율이 제한되면 learning rate의 영향을 정확히 기술할 수 있다.
            </p>}/>
            <Theorem title={t("decrease of the objective in one step", "한 step에서 목적함수의 감소")}>
                <T en={<p>
                    Suppose that <M x="\lVert \nabla J(\theta) - \nabla J(\theta') \rVert \le \Lambda \lVert \theta - \theta' \rVert"/> for all{" "}
                    <M x="\theta, \theta'"/>. Then the step with the exact gradient satisfies{" "}
                    <M x="J(\theta - \eta \nabla J(\theta)) \le J(\theta) - \eta \left(1 - \tfrac{\Lambda \eta}{2}\right) \lVert \nabla J(\theta) \rVert^2"/>.
                    In particular, the objective decreases whenever <M x="0 < \eta < 2/\Lambda"/> and <M x="\nabla J(\theta) \ne 0"/>.
                </p>} ko={<p>
                    모든 <M x="\theta, \theta'"/>에 대해{" "}
                    <M x="\lVert \nabla J(\theta) - \nabla J(\theta') \rVert \le \Lambda \lVert \theta - \theta' \rVert"/>라고 하자. 그러면 정확한
                    gradient를 사용한 step은{" "}
                    <M x="J(\theta - \eta \nabla J(\theta)) \le J(\theta) - \eta \left(1 - \tfrac{\Lambda \eta}{2}\right) \lVert \nabla J(\theta) \rVert^2"/>을
                    만족한다. 특히 <M x="0 < \eta < 2/\Lambda"/>이고 <M x="\nabla J(\theta) \ne 0"/>이면 목적함수가 감소한다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<>
                    <p>
                        Let <M x="d = -\eta \nabla J(\theta)"/>. The fundamental theorem of calculus along the segment from <M x="\theta"/> to{" "}
                        <M x="\theta + d"/> gives{" "}
                        <M x="J(\theta + d) = J(\theta) + \int_0^1 \nabla J(\theta + s d)^{\top} d \, ds"/>. Adding and subtracting{" "}
                        <M x="\nabla J(\theta)^{\top} d"/> yields
                    </p>
                    <p><M x="J(\theta + d) = J(\theta) + \nabla J(\theta)^{\top} d + \int_0^1 \big(\nabla J(\theta + s d) - \nabla J(\theta)\big)^{\top} d \, ds"/>.</p>
                    <p>
                        By the Cauchy–Schwarz inequality and the assumption, the integrand is at most <M x="\Lambda s \lVert d \rVert^2"/>, so the
                        integral is at most <M x="\tfrac{\Lambda}{2} \lVert d \rVert^2"/>. Substituting <M x="d"/> gives{" "}
                        <M x="-\eta \lVert \nabla J \rVert^2 + \tfrac{\Lambda}{2} \eta^2 \lVert \nabla J \rVert^2"/> for the two remaining terms,
                        which is the claim.
                    </p>
                </>} ko={<>
                    <p>
                        <M x="d = -\eta \nabla J(\theta)"/>라 하자. <M x="\theta"/>와 <M x="\theta + d"/>를 잇는 선분에 미적분학의 기본정리를
                        적용하면 <M x="J(\theta + d) = J(\theta) + \int_0^1 \nabla J(\theta + s d)^{\top} d \, ds"/>이다.{" "}
                        <M x="\nabla J(\theta)^{\top} d"/>를 더하고 빼면 다음을 얻는다.
                    </p>
                    <p><M x="J(\theta + d) = J(\theta) + \nabla J(\theta)^{\top} d + \int_0^1 \big(\nabla J(\theta + s d) - \nabla J(\theta)\big)^{\top} d \, ds"/></p>
                    <p>
                        Cauchy–Schwarz 부등식과 가정에 의해 피적분 함수는 <M x="\Lambda s \lVert d \rVert^2"/> 이하이므로 적분은{" "}
                        <M x="\tfrac{\Lambda}{2} \lVert d \rVert^2"/> 이하이다. <M x="d"/>를 대입하면 남은 두 항은{" "}
                        <M x="-\eta \lVert \nabla J \rVert^2 + \tfrac{\Lambda}{2} \eta^2 \lVert \nabla J \rVert^2"/>이 되어 주장이 성립한다.
                    </p>
                </>}/>
            </Proof>
            <T en={<p>
                The bound explains the two failure modes of the learning rate. A small <M x="\eta"/> gives a small decrease per step. A large{" "}
                <M x="\eta"/> can increase the objective: for <M x="J(\theta) = \tfrac{\Lambda}{2}\theta^2"/> the update is{" "}
                <M x="\theta \leftarrow (1 - \eta\Lambda)\,\theta"/>, which diverges for <M x="\eta > 2/\Lambda"/>. For a ReLU network the
                assumption holds at most locally, and <M x="J"/> is not convex, so the theorem does not guarantee a global minimum. In practice the learning rate is
                selected by comparing training runs, and it is decreased during training to reduce the effect of the noise in <M x="g_t"/>.
            </p>} ko={<p>
                이 부등식은 learning rate를 잘못 정했을 때의 두 가지 결과를 설명한다. <M x="\eta"/>가 작으면 step마다 감소량이 작다.{" "}
                <M x="\eta"/>가 크면 목적함수가 증가할 수 있다. 예를 들어 <M x="J(\theta) = \tfrac{\Lambda}{2}\theta^2"/>이면 갱신은{" "}
                <M x="\theta \leftarrow (1 - \eta\Lambda)\,\theta"/>이고, <M x="\eta > 2/\Lambda"/>에서 발산한다. ReLU 신경망에서는 가정이
                기껏해야 국소적으로 성립하고 <M x="J"/>가 convex가 아니므로 이 정리가 global minimum을 보장하지는 않는다. 실제로는 learning rate를 여러
                값으로 학습하여 비교해 정하고, <M x="g_t"/>에 포함된 noise의 영향을 줄이기 위해 학습 중에 감소시킨다.
            </p>}/>

            <h2>Backpropagation</h2>
            <T en={<p>
                Gradient descent requires the derivative of the loss with respect to every parameter. Perturbing one parameter at a time would need
                one evaluation of the network per parameter, which is 9,098 for the network on this page. Backpropagation (Rumelhart et al.,
                1986) obtains all derivatives from one evaluation and one pass in the reverse direction. It is the chain rule, organised so that
                each intermediate derivative is computed once. The intermediate derivatives are{" "}
                <M x="\delta^{(l)} = \partial L / \partial z^{(l)}"/>.
            </p>} ko={<p>
                Gradient descent에는 모든 파라미터에 대한 loss의 미분이 필요하다. 파라미터를 하나씩 바꾸어 미분을 구하면 파라미터마다 신경망을 한 번씩
                계산해야 하며, 이 페이지의 신경망에서는 9,098번이다. Backpropagation(Rumelhart et al., 1986)은 신경망을 한 번 계산한 뒤 반대
                방향으로 한 번 더 계산하여 모든 미분을 얻는다. Chain rule을 적용하되 중간 단계의 미분을 한 번씩만 계산하도록 순서를 정한 것이다.
                중간 단계의 미분은 <M x="\delta^{(l)} = \partial L / \partial z^{(l)}"/>이다.
            </p>}/>
            <Theorem title="backpropagation">
                <T en={<p>For the layers defined above and a loss that depends on the parameters only through the last <M x="z^{(l)}"/>,</p>}
                   ko={<p>앞에서 정의한 layer와, 마지막 <M x="z^{(l)}"/>을 통해서만 파라미터에 의존하는 loss에 대해 다음이 성립한다.</p>}/>
                <Equation x="\delta^{(l)} = \varphi'\big(z^{(l)}\big) \odot \big(W^{(l+1)}\big)^{\!\top} \delta^{(l+1)}, \qquad \frac{\partial L}{\partial W^{(l)}} = \delta^{(l)} \big(a^{(l-1)}\big)^{\!\top}, \qquad \frac{\partial L}{\partial b^{(l)}} = \delta^{(l)}" terms={[
                    ["\\delta^{(l)}", t("new term: derivative of the loss with respect to the weighted sums of layer l", "새로 추가된 항. l번째 layer의 가중합에 대한 loss의 미분")],
                    ["\\varphi'", t("derivative of the activation function", "activation function의 미분")],
                    ["z^{(l)}, a^{(l)}", t("weighted sums and activations of layer l", "l번째 layer의 가중합과 activation")],
                    ["W^{(l)}, b^{(l)}", t("weights and biases of layer l", "l번째 layer의 weight와 bias")],
                    ["\\odot", t("element-wise product", "element-wise product")],
                    ["L", t("loss", "loss")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<ol>
                    <li>The weight <M x="W^{(l)}_{ij}"/> affects the loss only through <M x="z^{(l)}_i = \sum_j W^{(l)}_{ij} a^{(l-1)}_j + b^{(l)}_i"/>.
                        The chain rule gives <M x="\partial L / \partial W^{(l)}_{ij} = \delta^{(l)}_i a^{(l-1)}_j"/>, which is entry{" "}
                        <M x="(i, j)"/> of the outer product. In the same way <M x="\partial L / \partial b^{(l)}_i = \delta^{(l)}_i \cdot 1"/>.</li>
                    <li>The component <M x="z^{(l)}_i"/> affects the loss through every component of <M x="z^{(l+1)}"/>, since{" "}
                        <M x="z^{(l+1)}_m = \sum_i W^{(l+1)}_{mi} \varphi(z^{(l)}_i) + b^{(l+1)}_m"/>. The chain rule for several intermediate
                        variables gives <M x="\delta^{(l)}_i = \sum_m \delta^{(l+1)}_m W^{(l+1)}_{mi} \varphi'(z^{(l)}_i)"/>.</li>
                    <li>The sum over <M x="m"/> is component <M x="i"/> of <M x="(W^{(l+1)})^{\top} \delta^{(l+1)}"/>. The factor{" "}
                        <M x="\varphi'(z^{(l)}_i)"/> does not depend on <M x="m"/>, which gives the element-wise product.</li>
                    <li>The recursion starts at the last layer, where <M x="\delta_j = p_j - \mathbb{1}[j = y]"/> by the previous section.</li>
                </ol>} ko={<ol>
                    <li>Weight <M x="W^{(l)}_{ij}"/>는 <M x="z^{(l)}_i = \sum_j W^{(l)}_{ij} a^{(l-1)}_j + b^{(l)}_i"/>를 통해서만 loss에
                        영향을 준다. Chain rule에 의해 <M x="\partial L / \partial W^{(l)}_{ij} = \delta^{(l)}_i a^{(l-1)}_j"/>이고, 이는
                        outer product의 <M x="(i, j)"/> 원소이다. 같은 방법으로{" "}
                        <M x="\partial L / \partial b^{(l)}_i = \delta^{(l)}_i \cdot 1"/>을 얻는다.</li>
                    <li><M x="z^{(l+1)}_m = \sum_i W^{(l+1)}_{mi} \varphi(z^{(l)}_i) + b^{(l+1)}_m"/>이므로 성분 <M x="z^{(l)}_i"/>는{" "}
                        <M x="z^{(l+1)}"/>의 모든 성분을 통해 loss에 영향을 준다. 중간 변수가 여러 개인 chain rule에 의해{" "}
                        <M x="\delta^{(l)}_i = \sum_m \delta^{(l+1)}_m W^{(l+1)}_{mi} \varphi'(z^{(l)}_i)"/>이다.</li>
                    <li><M x="m"/>에 대한 합은 <M x="(W^{(l+1)})^{\top} \delta^{(l+1)}"/>의 <M x="i"/>번째 성분이다.{" "}
                        <M x="\varphi'(z^{(l)}_i)"/>는 <M x="m"/>에 의존하지 않으므로 element-wise product로 묶인다.</li>
                    <li>점화식은 마지막 layer에서 시작하며, 앞 절에서 구한 대로 <M x="\delta_j = p_j - \mathbb{1}[j = y]"/>이다.</li>
                </ol>}/>
            </Proof>
            <T en={<p>
                For each layer the forward pass multiplies by <M x="W^{(l)}"/>, and the backward pass multiplies by its transpose and forms one outer
                product. Each of the three operations uses one multiplication per weight, so a gradient costs about three times as much as an evaluation of
                the network, independently of the number of parameters. The price is memory: the activations <M x="a^{(l)}"/> of all layers must be kept until the
                backward pass uses them. The factor <M x="\varphi'(z^{(l)})"/> and the matrix{" "}
                <M x="(W^{(l+1)})^{\top}"/> are multiplied once per layer. Products of many such factors can become very small or very large, a problem analysed
                for recurrent networks on the next page.
            </p>} ko={<p>
                각 layer에서 forward pass는 <M x="W^{(l)}"/>을 곱하고, backward pass는 그 transpose를 곱한 뒤 outer product를 한 번 계산한다. 세
                연산은 모두 weight마다 곱셈을 한 번 사용하므로, gradient의 계산량은 파라미터의 수와 무관하게 신경망을 한 번 계산하는 양의 약 세
                배이다. 대신 메모리가 필요하다. Backward pass에서 사용할 때까지 모든 layer의 activation <M x="a^{(l)}"/>을 저장해야 한다.
                Layer를 하나 지날 때마다 <M x="\varphi'(z^{(l)})"/>과 <M x="(W^{(l+1)})^{\top}"/>이 곱해진다. 이러한 인자를 많이 곱하면 결과가 매우
                작아지거나 매우 커질 수 있으며, 이 문제는 다음 페이지에서 recurrent network에 대해 분석한다.
            </p>}/>

            <h2>{t("Parameter Sharing and Local Connectivity", "Parameter sharing과 local connectivity")}</h2>
            <T en={<p>
                Consider a layer that maps a 28×28 image to 8 maps of the same size. A fully connected layer requires{" "}
                <M x="784 \times 6272 + 6272 = 4{,}923{,}520"/> parameters. A convolutional layer with 3×3 kernels requires{" "}
                <M x="8 \times (3 \times 3 + 1) = 80"/>. The reduction follows from two constraints. Under local connectivity, each output
                depends only on a 3×3 neighbourhood of the input. Under parameter sharing, all spatial positions use the same weights, which form the
                kernel. Both constraints encode assumptions about images: nearby pixels are strongly correlated, and the statistics of local patterns
                do not depend on position.
            </p>} ko={<p>
                28×28 이미지를 같은 크기의 map 8개로 변환하는 layer를 생각하자. Fully connected layer에는{" "}
                <M x="784 \times 6272 + 6272 = 4{,}923{,}520"/>개의 파라미터가 필요하다. 3×3 kernel을 쓰는 convolutional layer에는{" "}
                <M x="8 \times (3 \times 3 + 1) = 80"/>개가 필요하다. 이 차이는 두 가지 제약에서 나온다. Local connectivity는 각 출력이
                입력의 3×3 이웃에만 의존한다는 제약이고, parameter sharing은 모든 위치가 같은 weight를 사용한다는 제약이다. 공유하는 weight의 묶음을
                kernel이라고 한다. 두 제약은 이미지에 대한 가정을 나타낸다. 인접한 픽셀은 상관이 크며, 국소 패턴의 통계적 성질은 위치에 의존하지
                않는다는 가정이다.
            </p>}/>

            <h2>Convolution</h2>
            <T en={<p>For an input with <M x="C"/> maps, a layer with 3×3 kernels, unit stride and zero padding computes</p>}
               ko={<p>입력 map이 <M x="C"/>개일 때, 3×3 kernel, stride 1, zero padding을 쓰는 layer는 다음을 계산한다.</p>}/>
            <Equation x="z_{o,r,c} = b_o + \sum_{i=1}^{C} \sum_{u=-1}^{1} \sum_{v=-1}^{1} w_{o,i,u,v}\; x_{i,\,r+u,\,c+v}" terms={[
                ["z_{o,r,c}", t("output of kernel o at row r, column c, before the activation function", "o번 kernel의 r행 c열 출력. activation function을 적용하기 전의 값")],
                ["x_{i,r,c}", t("input map i at row r, column c, defined as 0 outside the image", "i번 입력 map의 r행 c열 값. 이미지 바깥에서는 0으로 정의한다")],
                ["w_{o,i,u,v}", t("weight of kernel o for input map i at offset (u, v)", "o번 kernel이 i번 입력 map의 offset (u, v)에 적용하는 weight")],
                ["b_o", t("bias of kernel o", "o번 kernel의 bias")],
                ["C", t("number of input maps", "입력 map의 개수")],
                ["u, v", t("row and column offsets within the kernel", "kernel 내부의 행, 열 offset")],
            ]}/>
            <T en={<p>
                The output of one kernel over all positions is called a feature map. A colour image has three input maps, one per colour
                channel, and each kernel then has separate weights for each of them. The equation is a special case of a fully connected layer in which
                most weights are 0 and the remaining ones are shared, so the results on backpropagation apply to it. The number of
                parameters with <M x="C'"/> kernels of size <M x="k \times k"/> is <M x="C'(Ck^2 + 1)"/> and does not depend on the size of the image.
                Each feature map is passed through the ReLU.
            </p>} ko={<p>
                Kernel 하나를 모든 위치에 적용한 출력을 feature map이라고 한다. 컬러 이미지는 color channel마다 하나씩 입력 map이 세 개이며,
                각 kernel은 입력 map마다 별도의 weight를 갖는다. 위 식은 대부분의 weight가 0이고 나머지가 공유되는 fully connected layer의 특수한
                경우이므로 backpropagation의 결과가 그대로 적용된다. 크기가 <M x="k \times k"/>인 kernel이 <M x="C'"/>개일 때 파라미터 수는{" "}
                <M x="C'(Ck^2 + 1)"/>이며 이미지의 크기와 무관하다. 각 feature map에는 ReLU를 적용한다.
            </p>}/>
            <Definition title={t("convolution and cross-correlation in one dimension", "일차원 convolution과 cross-correlation")}>
                <Equation x="(h * x)[r] = \sum_{u} h[u]\, x[r - u], \qquad (w \star x)[r] = \sum_{u} w[u]\, x[r + u]" terms={[
                    ["h * x", t("convolution of h and x", "h와 x의 convolution")],
                    ["w \\star x", t("cross-correlation of w and x", "w와 x의 cross-correlation")],
                    ["r", t("output position, an integer", "출력 위치. 정수")],
                    ["u", t("summation index over all integers. The kernels h and w are 0 outside a finite interval", "모든 정수에 대한 합의 index. kernel h와 w는 유한한 구간 밖에서 0이다")],
                ]}/>
            </Definition>
            <T en={<p>
                The two operations differ only in the orientation of the kernel: substituting <M x="u \to -u"/> shows that{" "}
                <M x="w \star x = h * x"/> with <M x="h[u] = w[-u]"/>. In the terminology of signal processing, the layer above computes a
                cross-correlation. The set of functions it can represent is the same in both conventions, because the kernel is learned and
                training can produce the reflected kernel. The distinction matters when weights are exchanged between libraries and in the backward pass, where the
                reflected kernel appears.
            </p>} ko={<p>
                두 연산은 kernel의 방향만 다르다. <M x="u \to -u"/>로 치환하면 <M x="h[u] = w[-u]"/>일 때{" "}
                <M x="w \star x = h * x"/>임을 알 수 있다. 신호 처리의 용어로는 위 layer가 계산하는 것이 cross-correlation이다. Kernel은
                학습으로 정해지고 뒤집힌 kernel도 학습될 수 있으므로, 두 정의에서 표현할 수 있는 함수의 집합은 같다. 이 구별은 서로 다른 library
                사이에서 weight를 옮길 때와, 뒤집힌 kernel이 나타나는 backward pass에서 중요하다.
            </p>}/>
            <T en={<p>
                Parameter sharing can also be derived from a symmetry requirement. Let <M x="T_a"/> denote translation,{" "}
                <M x="(T_a x)[r] = x[r - a]"/>. A map <M x="\Phi"/> is called translation equivariant if{" "}
                <M x="\Phi(T_a x) = T_a \Phi(x)"/> for every <M x="a"/>: a translated input produces the same output, translated by the same amount.
            </p>} ko={<p>
                Parameter sharing은 대칭성에 대한 요구에서 유도할 수도 있다. 평행이동 <M x="T_a"/>를 <M x="(T_a x)[r] = x[r - a]"/>로
                정의하자. 모든 <M x="a"/>에 대해 <M x="\Phi(T_a x) = T_a \Phi(x)"/>이면 <M x="\Phi"/>가 translation equivariant하다고
                한다. 입력을 평행이동하면 같은 출력이 같은 양만큼 평행이동하여 나온다는 뜻이다.
            </p>}/>
            <Theorem title={t("convolution and translation equivariance", "convolution과 translation equivariance")}>
                <T en={<p>
                    Let <M x="\Phi"/> be a linear map on signals over the integers (or over the plane grid) that are nonzero at finitely many positions. Then{" "}
                    <M x="\Phi"/> is translation equivariant if and only if it is a convolution, <M x="\Phi(x) = h * x"/>, with{" "}
                    <M x="h = \Phi(e_0)"/>, where <M x="e_0"/> is 1 at position 0 and 0 elsewhere.
                </p>} ko={<p>
                    <M x="\Phi"/>를 유한개의 위치에서만 0이 아닌 정수 격자(또는 평면 격자) 위의 신호에 대한 선형 사상이라 하자.{" "}
                    <M x="\Phi"/>가 translation equivariant할 필요충분조건은 convolution <M x="\Phi(x) = h * x"/>로 표현되는 것이다. 이때{" "}
                    <M x="h = \Phi(e_0)"/>이고, <M x="e_0"/>은 위치 0에서 1, 나머지 위치에서 0인 신호이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<>
                    <p>
                        <strong>Convolutions are equivariant.</strong>{" "}
                        <M x="(h * T_a x)[r] = \sum_u h[u]\, x[(r - u) - a] = \sum_u h[u]\, x[(r - a) - u] = (h * x)[r - a]"/>, which is{" "}
                        <M x="T_a(h * x)"/> at position <M x="r"/>.
                    </p>
                    <p>
                        <strong>Equivariant linear maps are convolutions.</strong> Every admissible signal is the finite sum{" "}
                        <M x="x = \sum_s x[s]\, T_s e_0"/>. Linearity and then equivariance give{" "}
                        <M x="\Phi(x) = \sum_s x[s]\, \Phi(T_s e_0) = \sum_s x[s]\, T_s h"/>. At position <M x="r"/> this is{" "}
                        <M x="\sum_s x[s]\, h[r - s]"/>, and the substitution <M x="u = r - s"/> gives <M x="(h * x)[r]"/>. For images the
                        positions are pairs of integers and the argument is unchanged.
                    </p>
                </>} ko={<>
                    <p>
                        <strong>Convolution은 equivariant하다.</strong>{" "}
                        <M x="(h * T_a x)[r] = \sum_u h[u]\, x[(r - u) - a] = \sum_u h[u]\, x[(r - a) - u] = (h * x)[r - a]"/>이고, 이는 위치{" "}
                        <M x="r"/>에서 <M x="T_a(h * x)"/>의 값이다.
                    </p>
                    <p>
                        <strong>Equivariant한 선형 사상은 convolution이다.</strong> 조건을 만족하는 모든 신호는 유한합{" "}
                        <M x="x = \sum_s x[s]\, T_s e_0"/>으로 쓸 수 있다. 선형성과 equivariance를 차례로 적용하면{" "}
                        <M x="\Phi(x) = \sum_s x[s]\, \Phi(T_s e_0) = \sum_s x[s]\, T_s h"/>이다. 위치 <M x="r"/>에서의 값은{" "}
                        <M x="\sum_s x[s]\, h[r - s]"/>이고, <M x="u = r - s"/>로 치환하면 <M x="(h * x)[r]"/>이 된다. 이미지에서는 위치가 정수의
                        쌍이며 논증은 같다.
                    </p>
                </>}/>
            </Proof>
            <T en={<p>
                A bias that is equal at all positions and an activation function applied to each component also commute with translation, so a stack
                of convolutional layers is translation equivariant. The theorem concerns an unbounded grid. In a finite image the
                property holds only for units whose region does not reach the zero-padded border.
            </p>} ko={<p>
                모든 위치에서 같은 bias와 성분마다 적용하는 activation function도 평행이동과 교환 가능하다. 따라서 convolutional layer를 여러 개
                쌓은 구조도 translation equivariant하다. 이 정리는 경계가 없는 격자에 대한 것이다. 유한한 이미지에서는 의존하는 영역이 zero padding을
                적용한 경계에 닿지 않는 unit에서만 이 성질이 성립한다.
            </p>}/>

            <h2>{t("Output Size, Stride and Padding", "출력 크기, stride, padding")}</h2>
            <T en={<p>
                Padding adds <M x="P"/> rows or columns of zeros on each side of the input. The stride <M x="s"/> is the distance between
                consecutive positions of the kernel (Dumoulin &amp; Visin, 2016). In one dimension the kernel starts at positions{" "}
                <M x="0, s, 2s, \dots"/> of the padded input, whose length is <M x="N + 2P"/>. The placement starting at{" "}
                <M x="ms"/> fits if <M x="ms + k \le N + 2P"/>. Counting the integers <M x="m \ge 0"/> that satisfy this condition gives the output size:
            </p>} ko={<p>
                Padding은 입력의 양쪽에 0으로 채운 행 또는 열을 <M x="P"/>개씩 추가한다. Stride <M x="s"/>는 연속한 kernel 위치 사이의
                간격이다(Dumoulin &amp; Visin, 2016). 일차원에서 kernel은 길이가 <M x="N + 2P"/>인 padding된 입력의 위치{" "}
                <M x="0, s, 2s, \dots"/>에서 시작한다. <M x="ms"/>에서 시작하는 kernel은 <M x="ms + k \le N + 2P"/>일 때 입력 안에 들어간다. 이
                조건을 만족하는 정수 <M x="m \ge 0"/>의 개수가 출력 크기이다.
            </p>}/>
            <Equation x="O = \left\lfloor \frac{N + 2P - k}{s} \right\rfloor + 1" terms={[
                ["O", t("output size in one dimension", "한 축에서의 출력 크기")],
                ["N", t("input size", "입력 크기")],
                ["P", t("padding on each side", "양쪽에 각각 추가하는 padding")],
                ["k", t("kernel size", "kernel 크기")],
                ["s", t("stride", "stride")],
            ]}/>
            <T en={<p>
                With unit stride and odd <M x="k"/>, the choice <M x="P = (k-1)/2"/> gives <M x="O = N"/>. The layers on this page use{" "}
                <M x="k = 3"/> and <M x="P = 1"/>, so 28 rows remain 28. Without padding the size would be 26, and each further layer would
                remove two more rows. If the division is not exact, the floor discards the last positions: <M x="N = 28"/>, <M x="P = 1"/>,{" "}
                <M x="k = 3"/>, <M x="s = 2"/> gives <M x="\lfloor 27/2 \rfloor + 1 = 14"/>, and the last padded row is not read.
            </p>} ko={<p>
                Stride가 1이고 <M x="k"/>가 홀수일 때 <M x="P = (k-1)/2"/>로 정하면 <M x="O = N"/>이다. 이 페이지의 layer는{" "}
                <M x="k = 3"/>, <M x="P = 1"/>을 사용하므로 28행이 28행으로 유지된다. Padding이 없으면 26행이 되고, layer를 추가할 때마다 두 행씩
                줄어든다. 나누어떨어지지 않으면 내림에 의해 마지막 위치가 버려진다. 예를 들어 <M x="N = 28"/>, <M x="P = 1"/>,{" "}
                <M x="k = 3"/>, <M x="s = 2"/>이면 <M x="\lfloor 27/2 \rfloor + 1 = 14"/>이고, 마지막 padding 행은 읽지 않는다.
            </p>}/>

            <h2>{t("Pooling and Receptive Field", "Pooling과 receptive field")}</h2>
            <T en={<>
                <p>
                    Max pooling replaces each non-overlapping 2×2 block by its maximum. It has no parameters. It halves the height and width, which reduces the
                    cost of later layers, and it reduces the sensitivity of the output to small translations, since a maximum that moves within its block leaves the
                    output unchanged.
                </p>
                <p>
                    Pooling with stride 2 is equivariant only to translations by multiples of 2. Consider the signal{" "}
                    <M x="(0, 1, 1, 0, 0, 0)"/>. Its blocks <M x="(0,1), (1,0), (0,0)"/> have the maxima <M x="(1, 1, 0)"/>. After a
                    translation by one position, <M x="(0, 0, 1, 1, 0, 0)"/> gives <M x="(0, 1, 0)"/>, which is not a translate of the first output. Zhang
                    (2019) analyses this effect as aliasing caused by subsampling.
                </p>
                <p>
                    The receptive field of a unit is the set of input pixels on which its value depends. Let <M x="J_{l-1}"/> be the distance, in
                    input pixels, between adjacent units of layer <M x="l-1"/>. A unit of layer <M x="l"/> reads <M x="k_l"/> adjacent units. The
                    first and the last of them are <M x="(k_l - 1) J_{l-1}"/> pixels apart, and each covers <M x="R_{l-1}"/> pixels. The union is
                    therefore wider than <M x="R_{l-1}"/> by exactly this distance:
                </p>
            </>} ko={<>
                <p>
                    Max pooling은 서로 겹치지 않는 2×2 블록을 각 블록의 최댓값으로 대체한다. 파라미터는 없다. 높이와 너비가 절반이 되어 이후
                    layer의 계산량이 줄어든다. 최댓값이 블록 안에서 이동하면 출력이 변하지 않으므로, 작은 평행이동에 대한 출력의 sensitivity도
                    낮아진다.
                </p>
                <p>
                    Stride가 2인 pooling은 2의 배수만큼의 평행이동에 대해서만 equivariant하다. 신호 <M x="(0, 1, 1, 0, 0, 0)"/>을 보자. 블록{" "}
                    <M x="(0,1), (1,0), (0,0)"/>의 최댓값은 <M x="(1, 1, 0)"/>이다. 한 칸 평행이동한 <M x="(0, 0, 1, 1, 0, 0)"/>에서는{" "}
                    <M x="(0, 1, 0)"/>이 나오며, 이는 처음 출력을 평행이동한 것이 아니다. Zhang(2019)은 이 현상을 subsampling에 의한 aliasing으로
                    분석했다.
                </p>
                <p>
                    어떤 unit의 값이 의존하는 입력 픽셀의 집합을 receptive field라고 한다. <M x="J_{l-1}"/>을 <M x="l-1"/>번째 layer에서 인접한
                    두 unit의 간격(입력 픽셀 단위)이라 하자. <M x="l"/>번째 layer의 unit은 인접한 unit <M x="k_l"/>개를 읽는다. 그중 첫 unit과
                    마지막 unit은 <M x="(k_l - 1) J_{l-1}"/> 픽셀 떨어져 있고, 각각 <M x="R_{l-1}"/> 픽셀에 의존한다. 따라서 합집합의 폭은{" "}
                    <M x="R_{l-1}"/>보다 이 거리만큼 넓다.
                </p>
            </>}/>
            <Equation x="R_l = R_{l-1} + (k_l - 1)\, J_{l-1}, \qquad J_l = J_{l-1}\, s_l, \qquad R_0 = J_0 = 1" terms={[
                ["R_l", t("width of the receptive field after layer l, in input pixels", "l번째 layer 이후 receptive field의 폭(입력 픽셀 단위)")],
                ["J_l", t("spacing between adjacent units of layer l, in input pixels", "l번째 layer에서 인접한 두 unit의 간격(입력 픽셀 단위)")],
                ["k_l", t("kernel or block size of layer l", "l번째 layer의 kernel 또는 블록 크기")],
                ["s_l", t("stride of layer l", "l번째 layer의 stride")],
            ]}/>
            <T en={<p>
                The second equation holds because moving by one unit in layer <M x="l"/> moves the kernel by <M x="s_l"/> units of layer{" "}
                <M x="l-1"/>. For unit strides, <M x="R"/> grows linearly with depth: three layers with 3×3 kernels give a width of 7, the same as one 7×7 kernel, with{" "}
                <M x="3 \times 9 C^2 = 27C^2"/> instead of <M x="49 C^2"/> weights for <M x="C"/> input and output maps (Simonyan &amp; Zisserman,
                2014). Strides multiply the growth of all later layers. The recurrence gives the largest region that can influence a unit. Luo
                et al. (2016) show that the influence is distributed unevenly within it and is concentrated around its centre.
            </p>} ko={<p>
                두 번째 식은 <M x="l"/>번째 layer에서 unit 하나만큼 이동하면 kernel이 <M x="l-1"/>번째 layer에서 <M x="s_l"/>개 unit만큼
                이동하기 때문에 성립한다. Stride가 1이면 <M x="R"/>은 layer 수에 대해 선형으로 증가한다. 3×3 kernel을 쓰는 layer 세 개의 폭은
                7이며 이는 7×7 kernel 하나와 같다. 입력과 출력의 map이 <M x="C"/>개일 때 weight의 수는 <M x="49 C^2"/>이 아니라{" "}
                <M x="3 \times 9 C^2 = 27C^2"/>이다(Simonyan &amp; Zisserman, 2014). Stride는 이후 모든 layer에서 폭의 증가량에 곱해진다. 이
                점화식은 unit에 영향을 줄 수 있는 최대 영역을 나타낸다. Luo et al.(2016)은 그 영역 안에서 영향이 고르지 않으며 중심 부근에 집중됨을
                보였다.
            </p>}/>

            <h2>{t("Gradient of a Convolutional Layer", "Convolutional layer의 gradient")}</h2>
            <T en={<p>
                Let <M x="\delta_{o,r,c} = \partial L / \partial z_{o,r,c}"/> be given by the following layer. The weight{" "}
                <M x="w_{o,i,u,v}"/> occurs in the equation of <M x="z_{o,r,c}"/> for every position <M x="(r, c)"/>, with the
                factor <M x="x_{i,r+u,c+v}"/>. The chain rule sums over these occurrences. For the input, the value{" "}
                <M x="x_{i,r,c}"/> occurs in <M x="z_{o,r',c'}"/> exactly when <M x="r' + u = r"/> and <M x="c' + v = c"/>, that is, for{" "}
                <M x="r' = r - u"/> and <M x="c' = c - v"/>:
            </p>} ko={<p>
                <M x="\delta_{o,r,c} = \partial L / \partial z_{o,r,c}"/>가 다음 layer에서 주어졌다고 하자. Weight{" "}
                <M x="w_{o,i,u,v}"/>는 모든 위치 <M x="(r, c)"/>의 <M x="z_{o,r,c}"/> 식에 <M x="x_{i,r+u,c+v}"/>와 곱해져 나타난다. Chain
                rule은 이 모든 항을 더한다. 입력 값 <M x="x_{i,r,c}"/>는 <M x="r' + u = r"/>이고 <M x="c' + v = c"/>일 때, 즉{" "}
                <M x="r' = r - u"/>이고 <M x="c' = c - v"/>일 때 <M x="z_{o,r',c'}"/>의 식에 나타난다.
            </p>}/>
            <Equation x="\frac{\partial L}{\partial w_{o,i,u,v}} = \sum_{r,c} \delta_{o,r,c}\, x_{i,\,r+u,\,c+v}, \qquad \frac{\partial L}{\partial b_o} = \sum_{r,c} \delta_{o,r,c}, \qquad \frac{\partial L}{\partial x_{i,r,c}} = \sum_{o} \sum_{u,v} w_{o,i,u,v}\, \delta_{o,\,r-u,\,c-v}" terms={[
                ["\\delta_{o,r,c}", t("derivative of the loss with respect to the output of kernel o at (r, c)", "o번 kernel의 (r, c) 출력에 대한 loss의 미분")],
                ["w_{o,i,u,v}", t("weight of kernel o for input map i at offset (u, v)", "o번 kernel이 i번 입력 map의 offset (u, v)에 적용하는 weight")],
                ["b_o", t("bias of kernel o", "o번 kernel의 bias")],
                ["x_{i,r,c}", t("input map i at row r, column c", "i번 입력 map의 r행 c열 값")],
                ["L", t("loss", "loss")],
            ]}/>
            <T en={<p>
                The gradient of the kernel is the cross-correlation of <M x="\delta"/> with the input, and the gradient of the input is a true
                convolution of <M x="\delta"/> with the kernel. The implementation computes the latter with the forward routine by reflecting the
                kernel and exchanging its input and output maps. Max pooling is locally the identity on the maximal element and constant in the
                others, so it passes the gradient only to the maximal element of each block. If several elements are equal and maximal, the implementation divides the
                gradient among them. This occurs often after the ReLU, where a whole block can be 0. In that case the ReLU sets the gradient of these
                units to 0.
            </p>} ko={<p>
                Kernel의 gradient는 <M x="\delta"/>와 입력의 cross-correlation이고, 입력의 gradient는 <M x="\delta"/>와 kernel의
                convolution이다. 구현에서는 kernel을 뒤집고 입력 map과 출력 map의 순서를 맞바꾼 뒤 forward 계산 함수로 입력의 gradient를 구한다. Max pooling은
                국소적으로 최대 원소에 대해서는 항등 함수이고 나머지 원소에 대해서는 상수이다. 따라서 각 블록의 최대 원소에만 gradient를 전파한다.
                최대인 원소가 여러 개이면 구현에서는 gradient를 똑같이 나눈다. ReLU 뒤에서는 블록 전체가 0인 경우가 많아 이런 상황이 자주 생기지만, 이
                경우 해당 unit의 gradient는 ReLU에서 0이 된다.
            </p>}/>

            <h2>{t("One Training Step by Hand", "학습 한 step의 계산 예")}</h2>
            <Example title={t("a 2×2 kernel, ReLU and a linear classifier", "2×2 kernel, ReLU, linear classifier")}>
                <T en={<p>
                    The network has a 3×3 input, one 2×2 kernel without padding, the ReLU, and a fully connected layer with two classes. The offsets are{" "}
                    <M x="u, v \in \{0, 1\}"/>, all biases are 0, and the label is class 2.
                </p>} ko={<p>
                    3×3 입력, padding이 없는 2×2 kernel 하나, ReLU, class가 두 개인 fully connected layer로 이루어진 신경망이다. Offset은{" "}
                    <M x="u, v \in \{0, 1\}"/>이고, bias는 모두 0이며, label은 class 2이다.
                </p>}/>
                <Equation x="x = \begin{pmatrix} 1 & 0 & 2 \\ 0 & 2 & 1 \\ 1 & 1 & 0 \end{pmatrix}, \qquad w = \begin{pmatrix} 1 & -1 \\ 0 & 1 \end{pmatrix}, \qquad V = \begin{pmatrix} 0.5 & -1 & 0 & -0.5 \\ 0 & 1 & 1 & 0 \end{pmatrix}" terms={[
                    ["x", t("input", "입력")],
                    ["w", t("kernel. Row u, column v contains the weight at offset (u, v)", "kernel. u행 v열이 offset (u, v)의 weight이다")],
                    ["V", t("weights of the fully connected layer, one row per class. The four columns correspond to the outputs of the convolution, read row by row", "fully connected layer의 weight. class마다 한 행이며, 네 열은 convolution의 출력을 행 순서로 읽은 것에 대응한다")],
                ]}/>
                <T en={<ol>
                    <li><strong>Convolution.</strong> The output size is <M x="3 - 2 + 1 = 2"/>. The four sums are{" "}
                        <M x="z_{11} = 1 \cdot 1 - 1 \cdot 0 + 0 \cdot 0 + 1 \cdot 2 = 3"/>,{" "}
                        <M x="z_{12} = 0 - 2 + 0 + 1 = -1"/>, <M x="z_{21} = 0 - 2 + 0 + 1 = -1"/> and{" "}
                        <M x="z_{22} = 2 - 1 + 0 + 0 = 1"/>.</li>
                    <li><strong>ReLU.</strong> The activations are <M x="a = (3, 0, 0, 1)"/>.</li>
                    <li><strong>Scores and loss.</strong> The scores are <M x="s = Va = (1.5 - 0.5,\; 0) = (1, 0)"/>. The softmax gives{" "}
                        <M x="p = (0.7311, 0.2689)"/>, and <M x="L = -\log 0.2689 = 1.3133"/>.</li>
                    <li><strong>Backward, classifier.</strong> <M x="\partial L / \partial s = p - (0, 1) = (0.7311, -0.7311)"/>. The gradient of{" "}
                        <M x="V"/> is the outer product with <M x="a"/>, with rows <M x="(2.1932, 0, 0, 0.7311)"/> and{" "}
                        <M x="(-2.1932, 0, 0, -0.7311)"/>. The gradient of <M x="a"/>,{" "}
                        <M x="V^{\top}(0.7311, -0.7311)"/>, has the components 0.3655, −1.4621, −0.7311 and −0.3655.</li>
                    <li><strong>Backward, ReLU.</strong> The second and third units have negative sums, so{" "}
                        <M x="\delta = (0.3655, 0, 0, -0.3655)"/>.</li>
                    <li><strong>Backward, kernel.</strong> The kernel gradient is the sum of the input patches weighted by{" "}
                        <M x="\delta"/>:</li>
                </ol>} ko={<ol>
                    <li><strong>Convolution.</strong> 출력 크기는 <M x="3 - 2 + 1 = 2"/>이다. 네 개의 합은{" "}
                        <M x="z_{11} = 1 \cdot 1 - 1 \cdot 0 + 0 \cdot 0 + 1 \cdot 2 = 3"/>,{" "}
                        <M x="z_{12} = 0 - 2 + 0 + 1 = -1"/>, <M x="z_{21} = 0 - 2 + 0 + 1 = -1"/>,{" "}
                        <M x="z_{22} = 2 - 1 + 0 + 0 = 1"/>이다.</li>
                    <li><strong>ReLU.</strong> Activation은 <M x="a = (3, 0, 0, 1)"/>이다.</li>
                    <li><strong>Score와 loss.</strong> Score는 <M x="s = Va = (1.5 - 0.5,\; 0) = (1, 0)"/>이다. Softmax의 결과는{" "}
                        <M x="p = (0.7311, 0.2689)"/>이고 <M x="L = -\log 0.2689 = 1.3133"/>이다.</li>
                    <li><strong>Backward, classifier.</strong> <M x="\partial L / \partial s = p - (0, 1) = (0.7311, -0.7311)"/>이다.{" "}
                        <M x="V"/>의 gradient는 <M x="a"/>와의 outer product이며, 두 행은 <M x="(2.1932, 0, 0, 0.7311)"/>과{" "}
                        <M x="(-2.1932, 0, 0, -0.7311)"/>이다. <M x="a"/>의 gradient는{" "}
                        <M x="V^{\top}(0.7311, -0.7311)"/>이고, 성분은 차례로 0.3655, −1.4621, −0.7311, −0.3655이다.</li>
                    <li><strong>Backward, ReLU.</strong> 둘째와 셋째 unit의 가중합이 음수이므로 <M x="\delta = (0.3655, 0, 0, -0.3655)"/>이다.</li>
                    <li><strong>Backward, kernel.</strong> Kernel의 gradient는 입력 patch를 <M x="\delta"/>로 가중하여 더한 값이다.</li>
                </ol>}/>
                <Equation x="\frac{\partial L}{\partial w} = 0.3655 \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix} - 0.3655 \begin{pmatrix} 2 & 1 \\ 1 & 0 \end{pmatrix} = \begin{pmatrix} -0.3655 & -0.3655 \\ -0.3655 & 0.7311 \end{pmatrix}" terms={[
                    ["\\partial L / \\partial w", t("gradient of the loss with respect to the kernel. The two matrices are the input patches at positions (1, 1) and (2, 2)", "kernel에 대한 loss의 gradient. 두 행렬은 위치 (1, 1)과 (2, 2)의 입력 patch이다")],
                ]}/>
                <T en={<p>
                    The gradient of the kernel bias is <M x="0.3655 - 0.3655 = 0"/>, and that of the classifier biases is{" "}
                    <M x="(0.7311, -0.7311)"/>. A step with <M x="\eta = 0.1"/> on all parameters gives the kernel{" "}
                    <M x="\begin{pmatrix} 1.0366 & -0.9634 \\ 0.0366 & 0.9269 \end{pmatrix}"/>. Recomputing the forward pass gives the scores{" "}
                    <M x="(0.0813, 0.7908)"/>, a probability of 0.6703 for the correct class, and a loss of 0.4000. The first-order model predicts a decrease of{" "}
                    <M x="\eta \lVert g \rVert^2 = 1.269"/>, whereas the actual decrease is 0.913. The difference is the effect of the curvature.
                </p>} ko={<p>
                    Kernel bias의 gradient는 <M x="0.3655 - 0.3655 = 0"/>이고, classifier bias의 gradient는 <M x="(0.7311, -0.7311)"/>이다. 모든
                    파라미터에 <M x="\eta = 0.1"/>인 step을 적용하면 kernel은{" "}
                    <M x="\begin{pmatrix} 1.0366 & -0.9634 \\ 0.0366 & 0.9269 \end{pmatrix}"/>가 된다. Forward pass를 다시 계산하면 score는{" "}
                    <M x="(0.0813, 0.7908)"/>, 정답 class의 확률은 0.6703, loss는 0.4000이다. 일차 근사가 예측하는 감소량은{" "}
                    <M x="\eta \lVert g \rVert^2 = 1.269"/>이지만 실제 감소량은 0.913이다. 이 차이는 loss의 곡률 때문에 생긴다.
                </p>}/>
            </Example>

            <h2>{t("The Trained Network", "학습한 신경망")}</h2>
            <T en={<p>
                Table 2 applies the formulas above to the network on this page. The number of multiplications of a convolutional layer
                is the number of its outputs times <M x="Ck^2"/>, because every output is a sum of that many products.
            </p>} ko={<p>
                표 2는 위의 식을 이 페이지의 신경망에 적용한 결과이다. 출력 하나가 <M x="Ck^2"/>개의 곱을 더한 값이므로, convolutional layer의
                곱셈 횟수는 출력의 수에 <M x="Ck^2"/>을 곱한 값이다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Layers of the network", "표 2. 신경망의 layer 구성")}</caption>
                <thead><tr>
                    <th>layer</th><th>{t("output", "출력")}</th><th>{t("parameters", "파라미터")}</th><th>{t("multiplications", "곱셈 횟수")}</th><th><M x="R_l"/></th><th><M x="J_l"/></th>
                </tr></thead>
                <tbody>
                    <tr><th>convolution 3×3, ReLU</th><td>8×28×28</td><td>80</td><td>56,448</td><td>3</td><td>1</td></tr>
                    <tr><th>max pooling 2×2</th><td>8×14×14</td><td>0</td><td>0</td><td>4</td><td>2</td></tr>
                    <tr><th>convolution 3×3, ReLU</th><td>16×14×14</td><td>1,168</td><td>225,792</td><td>8</td><td>2</td></tr>
                    <tr><th>max pooling 2×2</th><td>16×7×7</td><td>0</td><td>0</td><td>10</td><td>4</td></tr>
                    <tr><th>fully connected</th><td>10</td><td>7,850</td><td>7,840</td><td>28</td><td></td></tr>
                </tbody>
            </table>
            <T en={<p>
                The convolutional layers contain 14% of the 9,098 parameters and perform 97% of the 290,080 multiplications. Parameter sharing
                reduces storage and the number of quantities to be estimated, but every shared weight is still applied at every position.
                The fully connected layer uses separate weights for each position and combines all 784 activations, so the property of translation equivariance ends
                there. The training procedure uses Adam, described below, for 4 epochs with batches of 64 images. The learning rate decreases linearly from{" "}
                <M x="2 \times 10^{-3}"/> to 0. Each batch is translated by up to two pixels in each direction.
            </p>} ko={<p>
                Convolutional layer는 파라미터 9,098개의 14%를 차지하고, 곱셈 290,080회의 97%를 수행한다. Parameter sharing은 저장해야 할 값과
                추정해야 할 값의 수를 줄이지만, 공유한 weight도 모든 위치에 적용해야 한다. Fully connected layer는 위치마다 다른 weight를
                사용하여 activation 784개를 모두 결합하므로, translation equivariance는 이 layer에서 성립하지 않는다. 학습에는 뒤에서 설명하는
                Adam을 사용했으며, 4 epoch 동안 batch size 64로 학습했다. Learning rate는 <M x="2 \times 10^{-3}"/>에서 0까지 선형으로 감소시켰다.
                각 batch는 가로와 세로로 최대 두 픽셀 평행이동했다.
            </p>}/>

            <Algorithm code={`def cnn(x):
    for layer in 1, 2:
        a ← conv(x, W, b) with zero padding       # 1
        a ← max(0, a)                             # 2
        x ← maximum of each 2 × 2 block of a      # 3
    z ← W_fcᵀ flatten(x) + b_fc                   # 4
    return softmax(z)

def train(images, labels):
    θ ← random kernels and weights, zero biases   # 5
    repeat:
        draw a batch and translate it
        p ← cnn(batch), keeping every activation  # 6
        δ ← (p − one_hot(labels)) / batch size    # 7
        g ← derivatives of all θ, last layer first  # 8
        θ ← optimiser step with g                 # 9`} steps={[
                {
                    en: "The same 3 × 3 kernels are applied at every position. Zero padding keeps the height and width.",
                    ko: "모든 위치에 같은 3 × 3 kernel을 적용한다. Zero padding을 쓰므로 높이와 너비가 유지된다.",
                },
                {
                    en: "ReLU is applied to every element.",
                    ko: "ReLU를 원소마다 적용한다.",
                },
                {
                    en: "Max pooling halves the height and the width.",
                    ko: "Max pooling으로 높이와 너비가 절반이 된다.",
                },
                {
                    en: "The fully connected layer computes one logit per class from all remaining activations.",
                    ko: "Fully connected layer는 남은 activation 전체에서 class마다 logit 하나를 계산한다.",
                },
                {
                    en: "Equal initial weights would give the units of a layer equal gradients, and the units would remain identical. Random values prevent this.",
                    ko: "Weight의 초깃값이 모두 같으면 한 layer의 unit들이 같은 gradient를 받아 계속 같은 값을 갖는다. 이를 막기 위해 무작위 값을 사용한다.",
                },
                {
                    en: "The backward pass needs the input of every layer, the sign of the sums before the ReLU and the position of each maximum.",
                    ko: "Backward pass에는 모든 layer의 입력, ReLU 이전 가중합의 부호, 각 최댓값의 위치가 필요하다.",
                },
                {
                    en: "This is the derivative of the mean cross-entropy with respect to the scores.",
                    ko: "평균 cross-entropy를 score로 미분한 값이다.",
                },
                {
                    en: "Backpropagation. The tests of the repository compare these derivatives with finite differences.",
                    ko: "Backpropagation이다. 저장소의 테스트는 이 미분을 finite difference와 비교한다.",
                },
                {
                    en: "The number of steps is fixed in advance. No parameter depends on the test images.",
                    ko: "Step 수는 미리 정한다. 테스트 이미지는 파라미터를 정하는 데 사용하지 않는다.",
                },
            ]}/>

            <h2>{t("Choice of the Optimiser", "Optimizer의 선택")}</h2>
            <T en={<p>
                Gradient descent uses one learning rate for all parameters, although their gradients can differ by orders of magnitude. Momentum replaces the gradient
                by an exponential moving average, which reduces the noise of the batches. Adam (Kingma &amp; Ba, 2014) also divides by a
                moving estimate of the magnitude of the gradient, separately for each parameter:
            </p>} ko={<p>
                Gradient descent는 모든 파라미터에 같은 learning rate를 사용하지만, gradient의 크기는 파라미터마다 크게 다를 수 있다. Momentum은
                gradient 대신 exponential moving average를 사용하여 batch에 의한 noise를 줄인다. Adam(Kingma &amp; Ba, 2014)은 여기에 더해
                파라미터마다 gradient 크기의 추정값으로 나눈다.
            </p>}/>
            <Equation x="\begin{aligned} m_t &= \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, & \hat m_t &= \frac{m_t}{1 - \beta_1^t} \\ v_t &= \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2, & \hat v_t &= \frac{v_t}{1 - \beta_2^t} \end{aligned} \qquad \theta_{t} = \theta_{t-1} - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}" terms={[
                ["g_t", t("gradient of the batch at step t. All operations are element-wise", "step t에서 batch의 gradient. 모든 연산은 원소별로 한다")],
                ["m_t, v_t", t("new terms: moving averages of the gradient and of its square, initialised to 0", "새로 추가된 항. gradient와 그 제곱의 moving average. 초깃값은 0")],
                ["\\beta_1, \\beta_2", t("decay rates, 0.9 and 0.999 on this page", "감쇠율. 이 페이지에서는 0.9와 0.999")],
                ["\\hat m_t, \\hat v_t", t("bias-corrected averages", "bias를 보정한 평균")],
                ["\\theta_t", t("parameters after step t", "step t 이후의 파라미터")],
                ["\\eta", t("learning rate", "learning rate")],
                ["\\epsilon", t("small constant that prevents division by zero, 10⁻⁸", "0으로 나누는 것을 막는 작은 상수. 10⁻⁸")],
            ]}/>
            <T en={<>
                <p>
                    The correction follows from unrolling the recurrence: <M x="m_t = (1 - \beta_1) \sum_{i=1}^{t} \beta_1^{t-i} g_i"/>. If the
                    expectation of <M x="g_i"/> is constant, the geometric series gives{" "}
                    <M x="\mathbb{E}[m_t] = (1 - \beta_1^t)\, \mathbb{E}[g]"/>. Without the correction, the averages would be too small at the
                    beginning. At the first step <M x="\hat m_1 = g_1"/> and <M x="\hat v_1 = g_1^2"/>, so every parameter with a nonzero gradient changes by
                    approximately <M x="\eta"/>, independently of the magnitude of its gradient.
                </p>
                <p>
                    Multiplying the loss by a positive constant leaves the Adam step unchanged up to <M x="\epsilon"/>, whereas an SGD step
                    scales with the constant. Adam is therefore less dependent on the scale of the gradients, and the network on this page and
                    the recurrent and attention models of the following pages are trained with its default constants. The learning rate must still be selected, and SGD with momentum
                    remains an alternative with one state variable per parameter instead of two.
                </p>
            </>} ko={<>
                <p>
                    보정항은 점화식을 펼치면 얻어진다. <M x="m_t = (1 - \beta_1) \sum_{i=1}^{t} \beta_1^{t-i} g_i"/>이고,{" "}
                    <M x="g_i"/>의 기댓값이 일정하면 등비급수의 합에 의해 <M x="\mathbb{E}[m_t] = (1 - \beta_1^t)\, \mathbb{E}[g]"/>이다. 보정하지
                    않으면 학습 초기의 평균이 실제보다 작다. 첫 step에서는 <M x="\hat m_1 = g_1"/>, <M x="\hat v_1 = g_1^2"/>이므로,
                    gradient가 0이 아닌 모든 파라미터가 gradient의 크기와 무관하게 약 <M x="\eta"/>만큼 변한다.
                </p>
                <p>
                    Loss에 양의 상수를 곱해도 Adam의 step은 <M x="\epsilon"/>의 영향을 제외하면 변하지 않지만, SGD의 step은 그 상수에 비례한다. 즉 Adam은
                    gradient의 크기에 덜 의존한다. 이 페이지의 신경망과 이후 페이지의 recurrent 모델, attention 모델은
                    Adam의 기본 상수로 학습했다. Learning rate는 여전히 선택해야 한다.
                    SGD with momentum은 파라미터마다 저장하는 상태가 두 개가 아니라 하나이며, Adam의 대안으로 쓰인다.
                </p>
            </>}/>

            <h2>{t("Initialisation, Batch Normalisation and Residual Connections", "Initialization, batch normalization, residual connection")}</h2>
            <T en={<p>
                Training becomes more difficult as the number of layers grows, because the scale of activations and gradients is multiplied at every layer. The first remedy
                is the scale of the initial weights. Let a unit compute <M x="z = \sum_{i=1}^{n} w_i a_i"/> with independent weights
                of mean 0 that are independent of the activations. Then <M x="\operatorname{Var}(z) = n \operatorname{Var}(w)\, \mathbb{E}[a^2]"/>. If the
                weighted sums <M x="z'"/> of the previous layer are symmetric around 0, the ReLU sets half of their second moment to 0, so{" "}
                <M x="\mathbb{E}[a^2] = \tfrac{1}{2} \operatorname{Var}(z')"/>. Together,
            </p>} ko={<p>
                Layer를 지날 때마다 activation과 gradient의 크기에 인자가 곱해지므로, layer가 많아지면 학습이 어려워진다. 첫 번째 대책은 weight 초깃값의
                크기를 정하는 것이다. Unit이 <M x="z = \sum_{i=1}^{n} w_i a_i"/>를 계산하고, weight는 평균이 0이며 서로 독립이고 activation과도
                독립이라고 하자. 그러면 <M x="\operatorname{Var}(z) = n \operatorname{Var}(w)\, \mathbb{E}[a^2]"/>이다. 이전 layer의 가중합{" "}
                <M x="z'"/>이 0을 중심으로 대칭이면 ReLU가 이차 모멘트의 절반을 0으로 만들므로{" "}
                <M x="\mathbb{E}[a^2] = \tfrac{1}{2} \operatorname{Var}(z')"/>이다. 두 식을 결합하면 다음을 얻는다.
            </p>}/>
            <Equation x="\operatorname{Var}(z) = \frac{n}{2} \operatorname{Var}(w)\, \operatorname{Var}(z') , \qquad \operatorname{Var}(w) = \frac{2}{n} \;\Longrightarrow\; \operatorname{Var}(z) = \operatorname{Var}(z')" terms={[
                ["z, z'", t("weighted sums in a layer and in the previous layer", "한 layer와 그 이전 layer의 가중합")],
                ["w", t("initial weight", "weight의 초깃값")],
                ["n", t("number of inputs of the unit, C k² for a convolution", "unit의 입력 수. convolution에서는 C k²")],
            ]}/>
            <T en={<p>
                This is the initialisation of He et al. (2015a). The network on this page uses it for both convolutional layers, with{" "}
                <M x="n = 9"/> and <M x="n = 72"/>. With half of this variance, the variance of the signal would be divided by 2 at every
                layer and would fall to <M x="2^{-20} \approx 10^{-6}"/> of its value after 20 layers. The condition holds only at the start of training.
                Batch normalisation (Ioffe &amp; Szegedy, 2015) imposes the scale throughout training by standardising each unit over the batch:
            </p>} ko={<p>
                이것이 He et al.(2015a)의 initialization이다. 이 페이지의 신경망은 두 convolutional layer에 이를 적용하며, <M x="n"/>은 각각 9와
                72이다. 분산을 이 값의 절반으로 정하면 신호의 분산이 layer마다 절반이 되어, 20개 layer를 지나면{" "}
                <M x="2^{-20} \approx 10^{-6}"/>배가 된다. 이 조건은 학습을 시작할 때만 성립한다. Batch normalization(Ioffe &amp; Szegedy, 2015)은
                각 unit을 batch에 대해 표준화하여 학습하는 동안 크기를 유지한다.
            </p>}/>
            <Equation x="\hat z_n = \frac{z_n - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}, \qquad \operatorname{BN}(z_n) = \gamma\, \hat z_n + \beta, \qquad \mu_{\mathcal{B}} = \frac{1}{B} \sum_{n} z_n, \quad \sigma_{\mathcal{B}}^2 = \frac{1}{B} \sum_n (z_n - \mu_{\mathcal{B}})^2" terms={[
                ["z_n", t("weighted sum of one unit for example n of the batch", "batch의 n번째 example에 대한 한 unit의 가중합")],
                ["\\mu_{\\mathcal{B}}, \\sigma_{\\mathcal{B}}^2", t("new terms: mean and variance over the batch. In a convolutional layer they are taken over the batch and all positions of a feature map", "새로 추가된 항. batch에 대한 평균과 분산. convolutional layer에서는 batch와 feature map의 모든 위치에 대해 구한다")],
                ["\\hat z_n", t("standardised value", "표준화한 값")],
                ["\\gamma, \\beta", t("new terms: learned scale and shift, one pair per unit or feature map", "새로 추가된 항. 학습되는 scale과 shift. unit 또는 feature map마다 한 쌍")],
                ["B", t("batch size", "batch size")],
                ["\\epsilon", t("small positive constant", "작은 양의 상수")],
            ]}/>
            <T en={<p>
                The output of a unit then depends on the other examples in the batch. At test time the batch statistics are replaced by averages
                collected during training, so that the prediction for an image does not depend on other images. The method fails for very small
                batches: with <M x="B = 1"/> in a fully connected layer, <M x="z_1 = \mu_{\mathcal{B}}"/> and the standardised value is always 0. Ioffe and Szegedy motivate the
                method by the change of the input distribution of each layer during training. Santurkar et al. (2018) present experiments against this
                explanation and attribute the effect to a smoother optimisation landscape. In both accounts, the practical effect
                is that larger learning rates can be used.
            </p>} ko={<p>
                이 경우 한 unit의 출력은 batch에 있는 다른 example에도 의존한다. 테스트할 때는 batch의 통계량 대신 학습 중에 구한 평균을 사용하여, 한
                이미지에 대한 예측이 다른 이미지에 의존하지 않게 한다. Batch가 매우 작으면 이 방법을 쓸 수 없다. Fully connected layer에서{" "}
                <M x="B = 1"/>이면 <M x="z_1 = \mu_{\mathcal{B}}"/>이므로 표준화한 값이 항상 0이다. Ioffe와 Szegedy는 학습 중에 각 layer의
                입력 분포가 변하는 것을 도입 이유로 들었다. Santurkar et al.(2018)은 이 설명에 반하는 실험을 제시하고, 효과의 원인을 더 매끄러운
                optimization landscape에서 찾았다. 두 설명 모두에서 실질적인 효과는 더 큰 learning rate를 사용할 수 있다는 것이다.
            </p>}/>
            <T en={<p>
                He et al. (2015b) observed that adding layers to an already deep network increased even the training error, so the cause was
                not overfitting. The larger network could represent the smaller one by setting the additional layers to the identity, but the
                optimiser did not find such a solution. A residual connection makes the identity easy to represent:
            </p>} ko={<p>
                He et al.(2015b)은 이미 깊은 신경망에 layer를 추가하면 학습 오차까지 증가하는 현상을 관찰했다. 학습 오차가 증가했으므로 원인은
                overfitting이 아니다. 추가한 layer를 항등 함수로 두면 큰 신경망이 작은 신경망을 표현할 수 있지만, optimizer는 이러한 해를 찾지 못했다.
                Residual connection은 항등 함수를 쉽게 표현할 수 있게 한다.
            </p>}/>
            <Equation x="a^{(l+1)} = a^{(l)} + F\big(a^{(l)}\big), \qquad \frac{\partial a^{(l+1)}}{\partial a^{(l)}} = I + \frac{\partial F}{\partial a^{(l)}}" terms={[
                ["a^{(l)}", t("activations at the input of block l", "l번째 block의 입력 activation")],
                ["F", t("new term: a small stack of layers, the residual function", "새로 추가된 항. 몇 개의 layer로 이루어진 residual function")],
                ["I", t("identity matrix. It requires that input and output have the same dimension", "identity 행렬. 입력과 출력의 차원이 같아야 한다")],
            ]}/>
            <T en={<p>
                If all weights of <M x="F"/> are 0, the block is the identity. The product of the Jacobians of <M x="n"/> blocks contains the
                identity as one of its terms after expansion, so there is a path along which the gradient reaches the first block without passing
                through any weight matrix. The network on this page has only two convolutional layers and uses neither batch
                normalisation nor residual connections. The transformer uses residual connections in every block.
            </p>} ko={<p>
                <M x="F"/>의 weight가 모두 0이면 block은 항등 함수이다. Block <M x="n"/>개의 Jacobian을 곱하여 전개하면 항 가운데 identity가
                포함된다. 즉 gradient가 weight 행렬을 거치지 않고 첫 block에 도달하는 경로가 있다. 이 페이지의 신경망은 convolutional layer가 두
                개뿐이므로 batch normalization과 residual connection을 사용하지 않는다. Transformer는 모든 block에서 residual connection을
                사용한다.
            </p>}/>

            <h2>{t("Overfitting and Regularisation", "Overfitting과 regularization")}</h2>
            <T en={<>
                <p>
                    The objective measures the error on the training images, whereas the quantity of interest is the error on new images from the same distribution. A
                    model overfits when it reduces the former by fitting properties of the particular sample at the expense of the latter. The
                    difference between the two errors is the generalisation gap. It is estimated with images that were used neither for training
                    nor for any decision about the model. Decisions such as the learning rate or the number of epochs are made on a separate
                    validation set, and the test set is used once at the end.
                </p>
                <p>Regularisation denotes modifications that aim to reduce the error on new data rather than the training error:</p>
                <ul>
                    <li><strong>Weight decay.</strong> Adding <M x="\tfrac{\lambda}{2} \lVert \theta \rVert^2"/> to the objective changes the SGD
                        step to <M x="\theta \leftarrow (1 - \eta\lambda)\,\theta - \eta g"/>, which shrinks every weight by a constant factor. In
                        Adam the added gradient <M x="\lambda\theta"/> would be divided by <M x="\sqrt{\hat v_t}"/> as well. AdamW therefore applies the shrinkage
                        separately (Loshchilov &amp; Hutter, 2017).</li>
                    <li><strong>Dropout</strong> (Srivastava et al., 2014). During training each activation is set to 0 with probability{" "}
                        <M x="q"/>. If the remaining ones are divided by <M x="1 - q"/>, the expectation is{" "}
                        <M x="(1 - q) \cdot a/(1 - q) + q \cdot 0 = a"/>, so the full network can be used at test time without a change of scale.</li>
                    <li><strong>Data augmentation.</strong> Training images are transformed in ways that preserve the label. The translations used on this
                        page state explicitly that the class does not depend on small shifts.</li>
                    <li><strong>Early stopping.</strong> Training ends when the error on the validation set no longer decreases.</li>
                </ul>
                <p>
                    The network on this page attains 98.15% on the 60,000 training images and 98.42% on the 10,000 test images, both without translation. There is no indication of
                    overfitting, which is consistent with a model that has fewer parameters than training images. A larger network would reduce
                    the training error further, and the methods above would then become relevant.
                </p>
            </>} ko={<>
                <p>
                    목적함수는 학습 이미지에서의 오차를 나타내지만, 실제로 줄이려는 것은 같은 분포에서 나온 새로운 이미지에서의 오차이다. 모델이 특정
                    학습 sample의 성질에 맞추어 전자를 줄이면서 후자가 커지는 현상을 overfitting이라고 한다. 두 오차의 차이가 generalization gap이다.
                    이 값은 학습에도, 모델에 관한 어떤 결정에도 사용하지 않은 이미지로 추정한다. Learning rate나 epoch 수와 같은 결정은 별도의 validation
                    set으로 하고, test set은 마지막에 한 번만 사용한다.
                </p>
                <p>Regularization은 학습 오차보다 새로운 데이터에서의 오차를 줄이기 위한 수정을 말한다.</p>
                <ul>
                    <li><strong>Weight decay.</strong> 목적함수에 <M x="\tfrac{\lambda}{2} \lVert \theta \rVert^2"/>을 더하면 SGD step은{" "}
                        <M x="\theta \leftarrow (1 - \eta\lambda)\,\theta - \eta g"/>가 되어 모든 weight가 일정한 비율로 줄어든다. Adam에서는 더해진
                        gradient <M x="\lambda\theta"/>도 <M x="\sqrt{\hat v_t}"/>로 나누어진다. AdamW는 이 감소를 gradient와 분리하여
                        적용한다(Loshchilov &amp; Hutter, 2017).</li>
                    <li><strong>Dropout</strong>(Srivastava et al., 2014). 학습할 때 각 activation을 확률 <M x="q"/>로 0으로 만든다. 남은 값을{" "}
                        <M x="1 - q"/>로 나누면 기댓값이 <M x="(1 - q) \cdot a/(1 - q) + q \cdot 0 = a"/>이므로, 테스트할 때 크기를 바꾸지 않고
                        전체 신경망을 사용할 수 있다.</li>
                    <li><strong>Data augmentation.</strong> Label을 바꾸지 않는 변환을 학습 이미지에 적용한다. 이 페이지에서 사용한 평행이동은 class가
                        작은 이동에 의존하지 않는다는 정보를 데이터로 제공한다.</li>
                    <li><strong>Early stopping.</strong> Validation set에서의 오차가 더 이상 감소하지 않으면 학습을 끝낸다.</li>
                </ul>
                <p>
                    이 페이지의 신경망의 정확도는 평행이동을 적용하지 않은 학습 이미지 60,000장에서 98.15%, 테스트 이미지 10,000장에서 98.42%이다.
                    Overfitting의 징후는 없으며, 이는 파라미터 수가 학습 이미지 수보다 적은 모델에서 예상할 수 있는 결과이다. 더 큰 신경망은 학습 오차를 더
                    줄일 수 있고, 이때 위의 방법이 필요해진다.
                </p>
            </>}/>

            <h2>Demo</h2>
            <T en={<p>
                Figure 1 shows the activations of the trained network for the given input. Selecting a unit marks the region of the preceding
                layer on which it depends. For a convolutional unit, the numerical evaluation of the sum in the section on convolution is also displayed. A drawn digit
                is rescaled and centred by its centre of mass, following the preprocessing of MNIST.
            </p>} ko={<p>
                그림 1은 주어진 입력에 대한 신경망의 activation이다. Unit을 선택하면 그 unit이 의존하는 이전 layer의 영역이 표시된다.
                Convolutional layer의 unit이면 convolution 절의 합을 실제 수치로 계산한 과정도 함께 표시된다. 직접 그린 숫자는 MNIST의 전처리 방식에
                따라 크기를 조정하고 무게중심을 중앙에 맞춘 뒤 입력한다.
            </p>}/>
            <CnnLab/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                Translation equivariance of the feature maps does not make the classifier invariant to translation. Table 3 reports the test
                accuracy when each image is translated by a fixed number of pixels without rescaling or centring.
            </p>} ko={<p>
                Feature map이 translation equivariant하더라도 classifier의 출력이 평행이동에 대해 불변인 것은 아니다. 표 3은 크기 조정이나 중심 맞춤
                없이 이미지를 정해진 픽셀 수만큼 평행이동했을 때의 테스트 정확도이다.
            </p>}/>
            <table>
                <caption>{t("Table 3. Accuracy on the 10,000 test images after translation, averaged over the directions up, down, left and right", "표 3. 테스트 이미지 10,000장을 평행이동한 뒤의 정확도. 상하좌우 네 방향의 평균")}</caption>
                <thead><tr><th>{t("translation (pixels)", "평행이동(픽셀)")}</th>{[0, 1, 2, 3, 4, 5, 6].map((n) => <th key={n}>{n}</th>)}</tr></thead>
                <tbody>
                    <tr><th>{t("accuracy (%)", "정확도(%)")}</th><td>98.42</td><td>98.25</td><td>97.39</td><td>94.53</td><td>84.94</td><td>64.27</td><td>41.91</td></tr>
                </tbody>
            </table>
            <T en={<>
                <p>
                    The accuracy decreases little within the two pixels used for data augmentation and strongly beyond them, since the fully connected layer
                    has separate weights for each position. Averaging each feature map over all positions before the classifier removes this
                    dependence on position, apart from the effects of the border and of subsampling. More generally, accuracy on MNIST does not transfer to inputs from a different distribution, such as digits with
                    a frame or a textured background.
                </p>
                <p>
                    The linear classifier also fixes the size of the input, and the architecture has no representation of temporal order. It is
                    therefore not directly applicable to sequences of variable length. Recurrent networks, treated on the next page,
                    address this limitation.
                </p>
            </>} ko={<>
                <p>
                    정확도는 data augmentation에 사용한 두 픽셀 이내에서는 조금만 감소하고, 그보다 크게 이동하면 크게 감소한다. Fully connected layer가
                    위치마다 다른 weight를 사용하기 때문이다. Classifier 앞에서 각 feature map을 모든 위치에 대해 평균하면, 경계와 subsampling의 영향을
                    제외하고 위치에 대한 의존이 없어진다. 일반적으로 MNIST에서 측정한 정확도는 테두리나 무늬 배경이 있는 숫자처럼 분포가 다른 입력에서는
                    유지되지 않는다.
                </p>
                <p>
                    또한 linear classifier 때문에 입력의 크기가 고정되며, 구조상 시간적 순서를 표현하지 않는다. 따라서 길이가 가변적인 sequence에는
                    직접 적용할 수 없다. 이 한계를 다루는 recurrent neural network는 다음 페이지에서 설명한다.
                </p>
            </>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/vision/cnn.py", code: python}, {path: "document/src/engine/cnn.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>D. E. Rumelhart, G. E. Hinton, R. J. Williams, <a href="https://doi.org/10.1038/323533a0">Learning representations by back-propagating errors</a>, Nature, 1986.</li>
                <li>Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, <a href="https://doi.org/10.1109/5.726791">Gradient-based learning applied to document recognition</a>, Proceedings of the IEEE, 1998.</li>
                <li>A. Krizhevsky, I. Sutskever, G. E. Hinton, <a href="https://doi.org/10.1145/3065386">ImageNet classification with deep convolutional neural networks</a>, Communications of the ACM, 2017 (NeurIPS 2012).</li>
                <li>M. D. Zeiler, R. Fergus, <a href="https://arxiv.org/abs/1311.2901">Visualizing and Understanding Convolutional Networks</a>, 2013.</li>
                <li>N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov, <a href="https://jmlr.org/papers/v15/srivastava14a.html">Dropout: A Simple Way to Prevent Neural Networks from Overfitting</a>, Journal of Machine Learning Research, 2014.</li>
                <li>K. Simonyan, A. Zisserman, <a href="https://arxiv.org/abs/1409.1556">Very Deep Convolutional Networks for Large-Scale Image Recognition</a>, 2014.</li>
                <li>D. P. Kingma, J. Ba, <a href="https://arxiv.org/abs/1412.6980">Adam: A Method for Stochastic Optimization</a>, 2014.</li>
                <li>K. He, X. Zhang, S. Ren, J. Sun, <a href="https://arxiv.org/abs/1502.01852">Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification</a>, 2015a.</li>
                <li>S. Ioffe, C. Szegedy, <a href="https://arxiv.org/abs/1502.03167">Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift</a>, 2015.</li>
                <li>K. He, X. Zhang, S. Ren, J. Sun, <a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning for Image Recognition</a>, 2015b.</li>
                <li>V. Dumoulin, F. Visin, <a href="https://arxiv.org/abs/1603.07285">A guide to convolution arithmetic for deep learning</a>, 2016.</li>
                <li>W. Luo, Y. Li, R. Urtasun, R. Zemel, <a href="https://arxiv.org/abs/1701.04128">Understanding the Effective Receptive Field in Deep Convolutional Neural Networks</a>, NeurIPS 2016.</li>
                <li>I. Loshchilov, F. Hutter, <a href="https://arxiv.org/abs/1711.05101">Decoupled Weight Decay Regularization</a>, 2017.</li>
                <li>S. Santurkar, D. Tsipras, A. Ilyas, A. Madry, <a href="https://arxiv.org/abs/1805.11604">How Does Batch Normalization Help Optimization?</a>, 2018.</li>
                <li>R. Zhang, <a href="https://arxiv.org/abs/1904.11486">Making Convolutional Networks Shift-Invariant Again</a>, 2019.</li>
            </ul>
        </>
    )
}

export default Cnn
