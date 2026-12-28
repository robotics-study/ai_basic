import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Definition, Example, Proof, Theorem} from "../ui/Statement"
import GraphLab from "../views/GraphLab"
import python from "../../../python/ai/foundations/autodiff.py?raw"
import typescript from "../engine/autodiff.ts?raw"

const Backpropagation = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                Automatic differentiation computes the derivatives of a function that is given as a program, by applying the chain rule to every operation that the program executes. Its reverse mode
                yields the gradient of a scalar function of any number of variables at a constant multiple of the cost of the function. Backpropagation is the reverse mode applied to a neural network. This page derives both modes and their cost, states the
                backpropagation theorem for layers, and treats the memory requirement and the numerical test of a gradient.
            </p>} ko={<p>
                Automatic differentiation은 프로그램으로 주어진 함수의 미분을 구하는 방법이며, 프로그램이 실행하는 모든 연산에 chain rule을 적용한다. Reverse mode를 쓰면 변수의 수와 무관하게, 함수를 계산하는 비용의
                상수 배로 스칼라 함수의 gradient를 얻는다. Backpropagation은 신경망에 적용한 reverse mode이다. 이 페이지에서는 forward mode와 reverse mode 및 각각의 계산량을 유도하고, layer에 대한 backpropagation 정리를 증명하며, 필요한 메모리와
                gradient의 수치 검증을 다룬다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<>
                <p>
                    Given is a program that computes <M x="f : \mathbb{R}^n \to \mathbb{R}"/>, for example the loss of a network with <M x="n"/> parameters. Sought is the gradient <M x="\nabla f(x)"/> at one point <M x="x"/>, with an error on the
                    order of the rounding error and at a cost that does not grow with <M x="n"/> beyond the cost of <M x="f"/> itself. Two obvious methods do not meet these requirements.
                </p>
                <ul>
                    <li><strong>Finite differences.</strong> The quotient <M x="(f(x + h e_i) - f(x - h e_i)) / (2h)"/> needs two evaluations of <M x="f"/> for each of the <M x="n"/> components. It is also inaccurate, as the last derivation of this page shows.</li>
                    <li><strong>One formula per derivative.</strong> If a closed expression is written for each partial derivative, common factors are repeated in all of them. In a network with <M x="L"/> layers of width <M x="m"/>, the derivative by a weight of the first layer is a sum
                        over all paths to the output, whose number is of order <M x="m^{L-1}"/>.</li>
                </ul>
            </>} ko={<>
                <p>
                    함수 <M x="f : \mathbb{R}^n \to \mathbb{R}"/>를 계산하는 프로그램이 주어진다. 파라미터가 <M x="n"/>개인 신경망의 loss가 그 예이다. 구하려는 것은 한 점 <M x="x"/>에서의 gradient <M x="\nabla f(x)"/>이다. 오차는 반올림 오차 정도여야 하고, 계산량은{" "}
                    <M x="f"/>의 계산량에 비례하되 그 비율이 <M x="n"/>에 따라 커지지 않아야 한다. 먼저 떠올릴 수 있는 두 방법은 이 조건을 만족하지 않는다.
                </p>
                <ul>
                    <li><strong>Finite difference.</strong> 몫 <M x="(f(x + h e_i) - f(x - h e_i)) / (2h)"/>을 계산하려면 <M x="n"/>개의 성분마다 <M x="f"/>를 두 번 계산해야 한다. 이 페이지의 마지막 유도에서 보듯이 정확도도 낮다.</li>
                    <li><strong>편미분마다 식을 하나씩 쓰는 방법.</strong> 각 편미분을 닫힌 식으로 쓰면 공통 인자가 모든 식에서 반복된다. Width가 <M x="m"/>인 layer가 <M x="L"/>개인 신경망에서 첫 layer의 weight에 대한 미분은 출력까지의 모든 경로에 대한
                        합이며, 경로의 수는 <M x="m^{L-1}"/>에 비례한다.</li>
                </ul>
            </>}/>

            <h2>{t("Computational Graphs", "Computational graph")}</h2>
            <T en={<p>
                A program that has been executed for one input is a finite sequence of elementary operations such as additions, multiplications and calls of <M x="\exp"/>. Loops and branches do not appear in this sequence, because it lists only what was executed.
            </p>} ko={<p>
                한 입력에 대해 실행된 프로그램은 덧셈, 곱셈, <M x="\exp"/>의 계산과 같은 기본 연산의 유한한 열이다. 이 열에는 실행된 연산만 나열되므로 반복문과 분기는 나타나지 않는다.
            </p>}/>
            <Definition title={t("evaluation trace and computational graph", "evaluation trace와 computational graph")}>
                <T en={<p>
                    An evaluation trace of <M x="f"/> at <M x="x"/> consists of the inputs <M x="v_{1-n} = x_1, \dots, v_0 = x_n"/> and the values <M x="v_i = \varphi_i\big((v_j)_{j \in \operatorname{pa}(i)}\big)"/> for <M x="i = 1, \dots, m"/>, where every{" "}
                    <M x="\varphi_i"/> is an elementary operation, every index in <M x="\operatorname{pa}(i)"/> is smaller than <M x="i"/>, and <M x="v_m = f(x)"/>. The computational graph has one node per value and an edge from{" "}
                    <M x="j"/> to <M x="i"/> for each <M x="j \in \operatorname{pa}(i)"/>. The elements of <M x="\operatorname{pa}(i)"/> are the parents of <M x="i"/>, and <M x="i"/> is a child of each of them.
                </p>} ko={<p>
                    <M x="x"/>에서 <M x="f"/>의 evaluation trace는 입력 <M x="v_{1-n} = x_1, \dots, v_0 = x_n"/>과 <M x="i = 1, \dots, m"/>에 대한 값 <M x="v_i = \varphi_i\big((v_j)_{j \in \operatorname{pa}(i)}\big)"/>으로 이루어진다. 여기서{" "}
                    <M x="\varphi_i"/>는 기본 연산이고, <M x="\operatorname{pa}(i)"/>의 모든 index는 <M x="i"/>보다 작으며, <M x="v_m = f(x)"/>이다. Computational graph는 값마다 노드를 하나씩 두고, 각 <M x="j \in \operatorname{pa}(i)"/>에 대해{" "}
                    <M x="j"/>에서 <M x="i"/>로 가는 edge를 둔 그래프이다. <M x="\operatorname{pa}(i)"/>의 원소를 <M x="i"/>의 parent라 하고, <M x="i"/>를 그 원소들의 child라 한다.
                </p>}/>
            </Definition>
            <T en={<p>
                All edges lead from smaller to larger indices, so the graph has no cycles. The elementary operations are assumed to be differentiable at the values that occur, and their local partial derivatives{" "}
                <M x="\partial \varphi_i / \partial v_j"/> are known in closed form. The two modes of automatic differentiation differ in the order in which these numbers are multiplied (Baydin et al., 2018).
            </p>} ko={<p>
                모든 edge는 작은 index에서 큰 index로 향하므로 그래프에 cycle이 없다. 기본 연산은 실제로 나타나는 값에서 미분 가능하다고 가정하며, 국소 편미분 <M x="\partial \varphi_i / \partial v_j"/>는 닫힌 식으로 알려져 있다. Automatic
                differentiation의 두 mode는 이 수들을 곱하는 순서가 다르다(Baydin et al., 2018).
            </p>}/>

            <h2>Forward Mode</h2>
            <T en={<p>
                The forward mode computes, together with each value, its derivative along one fixed direction <M x="u \in \mathbb{R}^n"/> of the inputs. This derivative is called the tangent, <M x="\dot v_i = \frac{d}{ds} v_i(x + su) \big|_{s=0}"/>. The chain rule expresses it by the tangents of the parents:
            </p>} ko={<p>
                Forward mode는 각 값과 함께 입력의 고정된 방향 <M x="u \in \mathbb{R}^n"/>에 대한 미분을 계산한다. 이 미분 <M x="\dot v_i = \frac{d}{ds} v_i(x + su) \big|_{s=0}"/>을 tangent라 한다. Chain rule에 의해 parent의 tangent로 다음과 같이 나타난다.
            </p>}/>
            <Equation x="\dot v_{k-n} = u_k \;\; (k = 1, \dots, n), \qquad \dot v_i = \sum_{j \in \operatorname{pa}(i)} \frac{\partial \varphi_i}{\partial v_j}\, \dot v_j \;\; (i = 1, \dots, m)" terms={[
                ["\\dot v_i", <T en={<>tangent: derivative of the value v<sub>i</sub> along the direction u</>} ko={<>tangent. 방향 u에 대한 v<sub>i</sub>의 미분</>}/>],
                ["u_k", t("component k of the direction", "방향의 k번째 성분")],
                ["\\operatorname{pa}(i)", t("parents of node i", "노드 i의 parent")],
                ["\\varphi_i", <T en={<>elementary operation that computes v<sub>i</sub></>} ko={<>v<sub>i</sub>를 계산하는 기본 연산</>}/>],
                ["n, m", t("number of inputs and of operations", "입력의 수와 연산의 수")],
            ]}/>
            <T en={<p>
                The result <M x="\dot v_m = \nabla f(x)^{\top} u"/> is a directional derivative. Tangents are computed in the same order as the values and can be discarded with them, so no trace has to be stored. The full gradient requires the{" "}
                <M x="n"/> directions <M x="u = e_1, \dots, e_n"/>, and hence <M x="n"/> passes. The forward mode is exact, but it has the same dependence on <M x="n"/> as finite differences.
            </p>} ko={<p>
                결과 <M x="\dot v_m = \nabla f(x)^{\top} u"/>는 방향 미분이다. Tangent는 값과 같은 순서로 계산되고 값과 함께 버릴 수 있으므로 trace를 저장하지 않아도 된다. 전체 gradient를 구하려면 <M x="n"/>개의 방향 <M x="u = e_1, \dots, e_n"/>에 대해
                계산을 <M x="n"/>번 반복해야 한다. Forward mode에는 근사 오차가 없지만, 계산량이 <M x="n"/>에 비례하는 점은 finite difference와 같다.
            </p>}/>

            <h2>Reverse Mode</h2>
            <T en={<p>
                The reverse mode fixes the output instead of the direction. For each node it computes the adjoint <M x="\bar v_i = \partial f / \partial v_i"/>. This is the derivative of the output with respect to <M x="v_i"/> when the operations after{" "}
                <M x="i"/> are evaluated as a function of <M x="v_i"/> and all other values computed up to <M x="i"/> are held constant.
            </p>} ko={<p>
                Reverse mode는 방향 대신 출력을 고정하고 각 노드의 adjoint <M x="\bar v_i = \partial f / \partial v_i"/>를 계산한다. 이는 <M x="i"/>까지 계산한 다른 값을 모두 상수로 두고 <M x="i"/> 이후의 연산을 <M x="v_i"/>의 함수로 보았을 때, <M x="v_i"/>에 대한 출력의 미분이다.
            </p>}/>
            <Theorem title={t("reverse mode", "reverse mode")}>
                <T en={<p>The adjoints satisfy the following recursion, which determines all of them in the order <M x="i = m, m-1, \dots, 1-n"/>. The adjoints of the inputs are the components of the gradient.</p>}
                   ko={<p>Adjoint는 다음 점화식을 만족하며, <M x="i = m, m-1, \dots, 1-n"/>의 순서로 모두 정해진다. 입력의 adjoint는 gradient의 성분이다.</p>}/>
                <Equation x="\bar v_m = 1, \qquad \bar v_j = \sum_{i \,:\, j \in \operatorname{pa}(i)} \bar v_i \, \frac{\partial \varphi_i}{\partial v_j}, \qquad \frac{\partial f}{\partial x_k} = \bar v_{k-n}" terms={[
                    ["\\bar v_j", <T en={<><b>new term:</b> adjoint, the derivative of the output with respect to the value v<sub>j</sub></>} ko={<><b>새로 추가된 항.</b> adjoint. 값 v<sub>j</sub>에 대한 출력의 미분</>}/>],
                    ["i : j \\in \\operatorname{pa}(i)", t("all children of node j", "노드 j의 모든 child")],
                    ["\\varphi_i", <T en={<>elementary operation that computes v<sub>i</sub></>} ko={<>v<sub>i</sub>를 계산하는 기본 연산</>}/>],
                    ["v_m", t("last value of the trace, the output f(x)", "trace의 마지막 값. 출력 f(x)")],
                    ["x_k", t("input k, stored as the value with index k − n", "k번째 입력. index가 k − n인 값으로 저장한다")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<ol>
                    <li>Let <M x="F_i(v_{1-n}, \dots, v_i)"/> be the output as a function of the values up to <M x="i"/>. Then <M x="F_m = v_m"/>, and the output of the program is <M x="f(x) = F_0(x_1, \dots, x_n)"/>.</li>
                    <li>Operation <M x="i"/> connects two consecutive functions: <M x="F_{i-1}(v_{1-n}, \dots, v_{i-1}) = F_i\big(v_{1-n}, \dots, v_{i-1}, \varphi_i((v_j)_{j \in \operatorname{pa}(i)})\big)"/>.</li>
                    <li>For <M x="j < i"/>, the chain rule gives{" "}
                        <M x="\frac{\partial F_{i-1}}{\partial v_j} = \frac{\partial F_i}{\partial v_j} + \frac{\partial F_i}{\partial v_i} \frac{\partial \varphi_i}{\partial v_j}"/>, where the last factor is 0 if <M x="j \notin \operatorname{pa}(i)"/>.</li>
                    <li>By definition <M x="\bar v_j = \partial F_j / \partial v_j"/>, taking <M x="F_0"/> for the inputs. Applying step 3 for <M x="i = m, m - 1, \dots"/> down to the first operation after <M x="j"/> adds the term{" "}
                        <M x="\bar v_i\, \partial \varphi_i / \partial v_j"/> for each child <M x="i"/> of <M x="j"/>. The starting value <M x="\partial F_m / \partial v_j"/> is 0 for <M x="j < m"/> and 1 for <M x="j = m"/>.</li>
                    <li>All children of <M x="j"/> have larger indices, so their adjoints are complete when <M x="\bar v_j"/> is computed. For the inputs, <M x="\bar v_{k-n} = \partial F_0 / \partial x_k"/> is the partial derivative of <M x="f"/>.</li>
                </ol>} ko={<ol>
                    <li><M x="i"/>까지의 값에 대한 함수로 본 출력을 <M x="F_i(v_{1-n}, \dots, v_i)"/>라 하자. <M x="F_m = v_m"/>이고, 프로그램의 출력은 <M x="f(x) = F_0(x_1, \dots, x_n)"/>이다.</li>
                    <li><M x="i"/>번째 연산은 이웃한 두 함수를 <M x="F_{i-1}(v_{1-n}, \dots, v_{i-1}) = F_i\big(v_{1-n}, \dots, v_{i-1}, \varphi_i((v_j)_{j \in \operatorname{pa}(i)})\big)"/>로 연결한다.</li>
                    <li><M x="j < i"/>일 때 chain rule에 의해{" "}
                        <M x="\frac{\partial F_{i-1}}{\partial v_j} = \frac{\partial F_i}{\partial v_j} + \frac{\partial F_i}{\partial v_i} \frac{\partial \varphi_i}{\partial v_j}"/>이다. 마지막 인자는 <M x="j \notin \operatorname{pa}(i)"/>이면 0이다.</li>
                    <li>정의에 의해 <M x="\bar v_j = \partial F_j / \partial v_j"/>이며, 입력에 대해서는 <M x="F_0"/>을 쓴다. 3을 <M x="i = m, m - 1, \dots"/>의 순서로 <M x="j"/> 다음 연산까지 적용하면 <M x="j"/>의 child <M x="i"/>마다 항{" "}
                        <M x="\bar v_i\, \partial \varphi_i / \partial v_j"/>가 하나씩 더해진다. 처음 값 <M x="\partial F_m / \partial v_j"/>는 <M x="j < m"/>이면 0, <M x="j = m"/>이면 1이다.</li>
                    <li><M x="j"/>의 child는 모두 index가 더 크므로, <M x="\bar v_j"/>를 계산할 때 child의 adjoint는 이미 정해져 있다. 입력에 대해서는 <M x="\bar v_{k-n} = \partial F_0 / \partial x_k"/>가 <M x="f"/>의 편미분이다.</li>
                </ol>}/>
            </Proof>
            <T en={<p>
                A value that is used several times receives one contribution from each use, and the contributions are added. An implementation that overwrites the adjoint instead of adding to it gives a wrong gradient only for such values, so the error can remain unnoticed
                in a test without shared values.
            </p>} ko={<p>
                여러 번 사용된 값은 사용될 때마다 항을 하나씩 받으며, 이 항들을 모두 더한다. 더하지 않고 덮어쓰는 구현에서는 이러한 값의 gradient만 틀리므로, 공유되는 값이 없는 test로는 오류를 발견할 수 없다.
            </p>}/>
            <Example title={t("both modes for a function of two variables", "변수가 두 개인 함수에 적용한 두 mode")}>
                <T en={<p>
                    Let <M x="f(x_1, x_2) = x_1 \tanh(x_1 x_2 + x_2)"/> and <M x="x = (1, 0.5)"/>. The trace has four operations. The reverse sweep starts in the last row and proceeds upwards, and the forward sweeps proceed downwards.
                </p>} ko={<p>
                    <M x="f(x_1, x_2) = x_1 \tanh(x_1 x_2 + x_2)"/>, <M x="x = (1, 0.5)"/>라 하자. Trace는 연산 네 개로 이루어진다. Reverse mode는 마지막 행에서 위로, forward mode는 아래로 계산한다.
                </p>}/>
                <table>
                    <thead><tr><th>{t("operation", "연산")}</th><th>{t("value", "값")}</th><th>{t("adjoint", "adjoint")}</th><th><M x="\dot v \;(u = e_1)"/></th><th><M x="\dot v \;(u = e_2)"/></th></tr></thead>
                    <tbody>
                        <tr><th><M x="x_1"/></th><td>1.0000</td><td><M x="0.5\,\bar v_1 + v_3\,\bar v_4 = 0.9716"/></td><td>1</td><td>0</td></tr>
                        <tr><th><M x="x_2"/></th><td>0.5000</td><td><M x="1\,\bar v_1 + 1\,\bar v_2 = 0.8399"/></td><td>0</td><td>1</td></tr>
                        <tr><th><M x="v_1 = x_1 x_2"/></th><td>0.5000</td><td><M x="\bar v_2 = 0.4200"/></td><td>0.5000</td><td>1.0000</td></tr>
                        <tr><th><M x="v_2 = v_1 + x_2"/></th><td>1.0000</td><td><M x="(1 - v_3^2)\,\bar v_3 = 0.4200"/></td><td>0.5000</td><td>2.0000</td></tr>
                        <tr><th><M x="v_3 = \tanh v_2"/></th><td>0.7616</td><td><M x="x_1\,\bar v_4 = 1.0000"/></td><td>0.2100</td><td>0.8399</td></tr>
                        <tr><th><M x="v_4 = x_1 v_3"/></th><td>0.7616</td><td>1</td><td>0.9716</td><td>0.8399</td></tr>
                    </tbody>
                </table>
                <T en={<p>
                    One reverse sweep gives <M x="\nabla f = (0.9716, 0.8399)"/> in its first two rows. The forward mode needs two sweeps and gives the same numbers in the last row. Both <M x="x_1"/> and <M x="x_2"/> are used twice, so their adjoints have two terms.
                </p>} ko={<p>
                    Reverse mode는 계산 한 번으로 처음 두 행에서 <M x="\nabla f = (0.9716, 0.8399)"/>를 얻는다. Forward mode는 두 번 계산하여 마지막 행에서 같은 값을 얻는다. <M x="x_1"/>과 <M x="x_2"/>는 각각 두 번 사용되므로 adjoint가 두 항의 합이다.
                </p>}/>
            </Example>
            <Theorem title={t("cost of the reverse mode", "reverse mode의 계산량")}>
                <T en={<p>
                    Let every elementary operation have at most two parents, and let each local partial derivative cost at most <M x="c"/> arithmetic operations once the values are known. If the trace has <M x="m"/> operations, the reverse sweep needs at most{" "}
                    <M x="2(c + 2)\,m"/> arithmetic operations. This number does not depend on <M x="n"/>.
                </p>} ko={<p>
                    모든 기본 연산의 parent가 최대 두 개이고, 값을 알고 있을 때 국소 편미분 하나의 계산에 산술 연산이 최대 <M x="c"/>번 필요하다고 하자. Trace의 연산이 <M x="m"/>개이면 reverse mode의 산술 연산은 최대 <M x="2(c + 2)\,m"/>번이다. 이 수는{" "}
                    <M x="n"/>에 의존하지 않는다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Each edge of the graph requires its local partial derivative, one multiplication by <M x="\bar v_i"/> and at most one addition, hence at most <M x="c + 2"/> operations. Each of the <M x="m"/> operations has at most two incoming edges, so there are at most <M x="2m"/> edges.
                </p>} ko={<p>
                    그래프의 edge마다 국소 편미분, <M x="\bar v_i"/>와의 곱셈 한 번, 덧셈 최대 한 번이 필요하므로 연산은 최대 <M x="c + 2"/>번이다. <M x="m"/>개의 연산에는 들어오는 edge가 각각 최대 두 개이므로 edge는 최대 <M x="2m"/>개이다.
                </p>}/>
            </Proof>
            <T en={<p>
                Linnainmaa (1976) used the recursion to analyze accumulated rounding errors, and Baur and Strassen (1983) proved a bound of this kind for the computation of all partial derivatives of a rational function. For a function with <M x="n"/> inputs and{" "}
                <M x="q"/> outputs the forward mode needs one sweep per input and the reverse mode one per output. The forward mode is therefore preferable if <M x="n"/> is much smaller than <M x="q"/>. The loss of a network has <M x="q = 1"/>.
            </p>} ko={<p>
                Linnainmaa(1976)는 이 점화식을 누적된 반올림 오차의 분석에 사용했고, Baur and Strassen(1983)은 유리함수의 모든 편미분을 계산할 때 이러한 형태의 상한이 성립함을 증명했다. 입력이 <M x="n"/>개, 출력이 <M x="q"/>개인 함수에서 forward mode는 입력마다,
                reverse mode는 출력마다 한 번씩 계산해야 한다. 따라서 <M x="n"/>이 <M x="q"/>보다 훨씬 작으면 forward mode가 유리하다. 신경망의 loss에서는 <M x="q = 1"/>이다.
            </p>}/>

            <h2>{t("Backpropagation in a Layered Network", "Layer로 이루어진 신경망의 backpropagation")}</h2>
            <T en={<p>
                In a network the elementary operations can be chosen as whole layers, whose local derivatives are matrices. The recursion then takes a compact form (Rumelhart et al., 1986). The layers are those of the page <PageLink slug="mlp"/>,{" "}
                <M x="z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}"/> and <M x="a^{(l)} = \varphi(z^{(l)})"/> with <M x="a^{(0)} = x"/>, and <M x="\delta^{(l)} = \partial L / \partial z^{(l)}"/> denotes the adjoint of the weighted sums.
            </p>} ko={<p>
                신경망에서는 layer 전체를 기본 연산으로 볼 수 있으며, 이때 국소 미분은 행렬이다. 그러면 점화식은 다음과 같이 간결해진다(Rumelhart et al., 1986). Layer는 <PageLink slug="mlp"/> 페이지와 같이{" "}
                <M x="z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}"/>, <M x="a^{(l)} = \varphi(z^{(l)})"/>, <M x="a^{(0)} = x"/>이고, <M x="\delta^{(l)} = \partial L / \partial z^{(l)}"/>은 가중합의 adjoint이다.
            </p>}/>
            <Theorem title="backpropagation">
                <T en={<p>For these layers and a loss that depends on the parameters only through the last <M x="z^{(l)}"/>,</p>}
                   ko={<p>이러한 layer와, 마지막 <M x="z^{(l)}"/>을 통해서만 파라미터에 의존하는 loss에 대해 다음이 성립한다.</p>}/>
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
                        <M x="z^{(l+1)}_m = \sum_i W^{(l+1)}_{mi} \varphi(z^{(l)}_i) + b^{(l+1)}_m"/>. These components are the children in the graph, so the
                        reverse mode gives <M x="\delta^{(l)}_i = \sum_m \delta^{(l+1)}_m W^{(l+1)}_{mi} \varphi'(z^{(l)}_i)"/>.</li>
                    <li>The sum over <M x="m"/> is component <M x="i"/> of <M x="(W^{(l+1)})^{\top} \delta^{(l+1)}"/>. The factor{" "}
                        <M x="\varphi'(z^{(l)}_i)"/> does not depend on <M x="m"/>, which gives the element-wise product.</li>
                    <li>The recursion starts at the last layer. For the cross-entropy of the softmax, the page <PageLink slug="linear-models"/> gives <M x="\delta_j = p_j - \mathbb{1}[j = y]"/>.</li>
                </ol>} ko={<ol>
                    <li>Weight <M x="W^{(l)}_{ij}"/>는 <M x="z^{(l)}_i = \sum_j W^{(l)}_{ij} a^{(l-1)}_j + b^{(l)}_i"/>를 통해서만 loss에
                        영향을 준다. Chain rule에 의해 <M x="\partial L / \partial W^{(l)}_{ij} = \delta^{(l)}_i a^{(l-1)}_j"/>이고, 이는
                        outer product의 <M x="(i, j)"/> 원소이다. 같은 방법으로{" "}
                        <M x="\partial L / \partial b^{(l)}_i = \delta^{(l)}_i \cdot 1"/>을 얻는다.</li>
                    <li><M x="z^{(l+1)}_m = \sum_i W^{(l+1)}_{mi} \varphi(z^{(l)}_i) + b^{(l+1)}_m"/>이므로 성분 <M x="z^{(l)}_i"/>는{" "}
                        <M x="z^{(l+1)}"/>의 모든 성분을 통해 loss에 영향을 준다. 이 성분들이 그래프에서 child에 해당하므로, reverse mode에 의해{" "}
                        <M x="\delta^{(l)}_i = \sum_m \delta^{(l+1)}_m W^{(l+1)}_{mi} \varphi'(z^{(l)}_i)"/>이다.</li>
                    <li><M x="m"/>에 대한 합은 <M x="(W^{(l+1)})^{\top} \delta^{(l+1)}"/>의 <M x="i"/>번째 성분이다.{" "}
                        <M x="\varphi'(z^{(l)}_i)"/>는 <M x="m"/>에 의존하지 않으므로 element-wise product로 묶인다.</li>
                    <li>점화식은 마지막 layer에서 시작한다. Softmax의 cross-entropy에서는 <PageLink slug="linear-models"/> 페이지에서 구한 대로 <M x="\delta_j = p_j - \mathbb{1}[j = y]"/>이다.</li>
                </ol>}/>
            </Proof>
            <T en={<p>
                For each layer the forward pass multiplies by <M x="W^{(l)}"/>, and the backward pass multiplies by its transpose and forms one outer
                product. Each of the three operations uses one multiplication per weight, so a gradient costs about three times as much as an evaluation of
                the network. The price is memory: the activations <M x="a^{(l)}"/> of all layers must be kept until the
                backward pass uses them. The factor <M x="\varphi'(z^{(l)})"/> and the matrix{" "}
                <M x="(W^{(l+1)})^{\top}"/> are multiplied once per layer. Products of many such factors can become very small or very large. The page <PageLink slug="normalization"/> treats this problem for deep networks and the page{" "}
                <PageLink slug="rnn"/> for recurrent networks.
            </p>} ko={<p>
                각 layer에서 forward pass는 <M x="W^{(l)}"/>을 곱하고, backward pass는 그 transpose를 곱한 뒤 outer product를 한 번 계산한다. 세
                연산은 모두 weight마다 곱셈을 한 번 사용하므로, gradient의 계산량은 신경망을 한 번 계산하는 양의 약 세
                배이다. 대신 메모리가 필요하다. Backward pass에서 사용할 때까지 모든 layer의 activation <M x="a^{(l)}"/>을 저장해야 한다.
                Layer를 하나 지날 때마다 <M x="\varphi'(z^{(l)})"/>과 <M x="(W^{(l+1)})^{\top}"/>이 곱해진다. 이러한 인자를 많이 곱하면 결과가 매우
                작아지거나 매우 커질 수 있다. 깊은 신경망의 경우는 <PageLink slug="normalization"/> 페이지에서, recurrent network의 경우는 <PageLink slug="rnn"/> 페이지에서 다룬다.
            </p>}/>
            <Example title={t("a network with three hidden ReLU units", "hidden ReLU unit이 세 개인 신경망")}>
                <T en={<p>The input is <M x="x = (2, 1)"/>, the output layer has two scores, and the label is class 1. The parameters and the forward pass are</p>}
                   ko={<p>입력은 <M x="x = (2, 1)"/>이고 출력은 score 두 개이며 label은 class 1이다. 파라미터와 forward pass는 다음과 같다.</p>}/>
                <Equation x="\begin{gathered} W^{(1)} = \begin{pmatrix} 1 & -1 \\ 1 & 1 \\ -1 & 0 \end{pmatrix}, \quad b^{(1)} = \begin{pmatrix} 0 \\ -1 \\ 1 \end{pmatrix}, \quad W^{(2)} = \begin{pmatrix} 1 & 0 & 2 \\ -1 & 1 & 1 \end{pmatrix}, \quad b^{(2)} = 0 \\ z^{(1)} = \begin{pmatrix} 1 \\ 2 \\ -1 \end{pmatrix}, \quad a^{(1)} = \begin{pmatrix} 1 \\ 2 \\ 0 \end{pmatrix}, \quad z^{(2)} = \begin{pmatrix} 1 \\ 1 \end{pmatrix} \\ p = \begin{pmatrix} 1/2 \\ 1/2 \end{pmatrix}, \quad L = \log 2 = 0.6931 \end{gathered}" terms={[
                    ["W^{(l)}, b^{(l)}", t("weights and biases of layer l", "l번째 layer의 weight와 bias")],
                    ["z^{(l)}, a^{(l)}", t("weighted sums and activations of layer l", "l번째 layer의 가중합과 activation")],
                    ["p", t("softmax of the scores", "score의 softmax")],
                    ["L", t("cross-entropy for class 1", "class 1에 대한 cross-entropy")],
                ]}/>
                <T en={<p>The backward pass starts with <M x="\delta^{(2)} = p - (1, 0)^{\top}"/>:</p>} ko={<p>Backward pass는 <M x="\delta^{(2)} = p - (1, 0)^{\top}"/>에서 시작한다.</p>}/>
                <Equation x="\begin{gathered} \delta^{(2)} = \begin{pmatrix} -1/2 \\ 1/2 \end{pmatrix}, \quad \big(W^{(2)}\big)^{\!\top} \delta^{(2)} = \begin{pmatrix} -1 \\ 1/2 \\ -1/2 \end{pmatrix}, \quad \delta^{(1)} = \begin{pmatrix} 1 \\ 1 \\ 0 \end{pmatrix} \odot \begin{pmatrix} -1 \\ 1/2 \\ -1/2 \end{pmatrix} = \begin{pmatrix} -1 \\ 1/2 \\ 0 \end{pmatrix} \\ \frac{\partial L}{\partial W^{(2)}} = \delta^{(2)} \big(a^{(1)}\big)^{\!\top} = \begin{pmatrix} -1/2 & -1 & 0 \\ 1/2 & 1 & 0 \end{pmatrix}, \quad \frac{\partial L}{\partial W^{(1)}} = \delta^{(1)} x^{\top} = \begin{pmatrix} -2 & -1 \\ 1 & 1/2 \\ 0 & 0 \end{pmatrix} \end{gathered}" terms={[
                    ["\\delta^{(l)}", t("derivative of the loss by the weighted sums of layer l", "l번째 layer의 가중합에 대한 loss의 미분")],
                    ["\\odot", t("element-wise product with φ′(z), which is 0 for the third unit", "φ′(z)와의 element-wise product. 셋째 unit에서 0이다")],
                    ["\\partial L / \\partial W^{(l)}", t("gradient of the weights of layer l", "l번째 layer의 weight에 대한 gradient")],
                ]}/>
                <T en={<p>
                    The third unit is inactive, so its input weights have the gradient 0, and its output weights also have the gradient 0 because its activation is 0. The derivatives by the biases are <M x="\delta^{(1)}"/> and <M x="\delta^{(2)}"/>, and the squared norm of the whole gradient is 10.5. A step with{" "}
                    <M x="\eta = 0.1"/> gives <M x="z^{(2)} = (1.9, -0.2)"/> and <M x="L = 0.1155"/>. The decrease is 0.5776, while the first-order prediction <M x="\eta \lVert \nabla L \rVert^2 = 1.05"/> exceeds the loss itself. The step is thus too long for the first-order approximation to be accurate.
                </p>} ko={<p>
                    셋째 unit은 가중합이 음수이므로 입력 weight의 gradient가 0이고, activation이 0이므로 출력 weight의 gradient도 0이다. Bias에 대한 미분은 <M x="\delta^{(1)}"/>과 <M x="\delta^{(2)}"/>이며, 전체 gradient의 norm의 제곱은 10.5이다.{" "}
                    <M x="\eta = 0.1"/>인 step 이후 <M x="z^{(2)} = (1.9, -0.2)"/>, <M x="L = 0.1155"/>이다. 감소량은 0.5776인데 일차 근사로 예측한 감소량 <M x="\eta \lVert \nabla L \rVert^2 = 1.05"/>는 loss 자체보다 크다. 즉 일차 근사가 정확하기에는 step이 크다.
                </p>}/>
            </Example>

            <h2>{t("Memory and Checkpointing", "메모리와 checkpointing")}</h2>
            <T en={<p>
                The reverse sweep reads the values in the opposite order of their computation. For a chain of <M x="L"/> layers with states of equal size, the direct method stores the input and all <M x="L"/> further states. Checkpointing stores only some of them and computes the others
                again (Griewank, 1992; Chen et al., 2016). Divide the chain into segments of <M x="k"/> layers. The first sweep keeps only the input of each segment. The segments are then processed in reverse order: each is evaluated again from its checkpoint, differentiated and discarded.
            </p>} ko={<p>
                Reverse mode는 값을 계산한 순서의 반대로 읽는다. 상태의 크기가 모두 같은 layer <M x="L"/>개의 chain에서 직접적인 방법은 입력과 이후의 상태 <M x="L"/>개를 모두 저장한다. Checkpointing은 일부만 저장하고 나머지는 다시 계산한다(Griewank, 1992; Chen et al.,
                2016). Chain을 layer <M x="k"/>개씩의 segment로 나눈다. 첫 계산에서는 각 segment의 입력만 저장한다. 그다음 segment를 역순으로 처리한다. 각 segment를 저장된 입력에서 다시 계산하여 미분한 뒤 그 상태를 버린다.
            </p>}/>
            <Theorem title={t("memory of checkpointing with equal segments", "크기가 같은 segment를 쓰는 checkpointing의 메모리")}>
                <T en={<p>
                    Let <M x="k"/> divide <M x="L"/>. The method evaluates <M x="2L"/> layers and stores at most <M x="L/k + k"/> states at a time. This number is at least <M x="2\sqrt{L}"/>, with equality for <M x="k = \sqrt{L}"/>.
                </p>} ko={<p>
                    <M x="k"/>가 <M x="L"/>의 약수라 하자. 이 방법은 layer를 <M x="2L"/>번 계산하고, 동시에 저장하는 상태는 최대 <M x="L/k + k"/>개이다. 이 수는 <M x="2\sqrt{L}"/> 이상이며 <M x="k = \sqrt{L}"/>일 때 등호가 성립한다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Each layer is evaluated once in the first sweep and once when its segment is processed. When the last segment is processed, all <M x="L/k"/> checkpoints are present and the segment adds the <M x="k"/> states after its checkpoint. For earlier segments fewer checkpoints remain. Finally,{" "}
                    <M x="L/k + k - 2\sqrt{L} = \big(\sqrt{L/k} - \sqrt{k}\big)^2 \ge 0"/>.
                </p>} ko={<p>
                    각 layer는 첫 계산에서 한 번, 그 layer가 속한 segment를 처리할 때 한 번 계산된다. 마지막 segment를 처리할 때는 checkpoint <M x="L/k"/>개가 모두 남아 있고, 여기에 checkpoint 이후의 상태 <M x="k"/>개가 더해진다. 그보다 앞의 segment를 처리할 때는 남아 있는
                    checkpoint가 더 적다. 끝으로 <M x="L/k + k - 2\sqrt{L} = \big(\sqrt{L/k} - \sqrt{k}\big)^2 \ge 0"/>이다.
                </p>}/>
            </Proof>
            <table>
                <caption>{t("Table 1. Largest number of stored states and number of layer evaluations for a chain of 64 tanh layers, counted by the implementation", "표 1. tanh layer 64개의 chain에서 저장한 상태의 최대 개수와 layer를 계산한 횟수. 구현에서 센 값")}</caption>
                <thead><tr><th><M x="k"/></th>{[1, 2, 4, 8, 16, 32, 64].map((k) => <th key={k}>{k}</th>)}<th>{t("direct", "직접")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("states", "상태")}</th>{[65, 34, 20, 16, 20, 34, 65].map((s, i) => <td key={i}>{s}</td>)}<td>65</td></tr>
                    <tr><th>{t("evaluations", "계산 횟수")}</th>{[1, 2, 4, 8, 16, 32, 64].map((k) => <td key={k}>128</td>)}<td>64</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The evaluation of the layers is only part of a training step, so the additional time is smaller than a factor of 2. Applying the method recursively within the segments reduces the memory further at the cost of more evaluations. Griewank (1992) shows that both memory and additional time can grow
                logarithmically with the length of the program.
            </p>} ko={<p>
                Layer의 계산은 학습 step의 일부이므로 전체 시간의 증가는 2배보다 작다. Segment 안에서 같은 방법을 재귀적으로 적용하면 계산 횟수가 늘어나는 대신 메모리가 더 줄어든다. Griewank(1992)는 메모리와 추가 시간이 모두 프로그램의 길이에 대해 로그로
                증가하도록 할 수 있음을 보였다.
            </p>}/>

            <h2>{t("Numerical Test of a Gradient", "Gradient의 수치 검증")}</h2>
            <T en={<p>
                Finite differences are too expensive for training but are the standard test of a hand-written derivative. Their step <M x="h"/> must balance two errors. By Taylor expansion the central difference deviates from the derivative by <M x="\tfrac{h^2}{6} f'''"/> to leading order. In addition, each value of{" "}
                <M x="f"/> has a rounding error of about <M x="\varepsilon |f|"/>, which is divided by <M x="h"/>:
            </p>} ko={<p>
                Finite difference는 학습에 쓰기에는 계산량이 너무 많지만, 직접 작성한 미분을 검증하는 표준적인 방법이다. 이때 step <M x="h"/>는 두 오차 사이에서 정해야 한다. Taylor 전개에 의해 central difference와 미분의 차는 가장 낮은 차수에서{" "}
                <M x="\tfrac{h^2}{6} f'''"/>이다. 또한 <M x="f"/>의 값에는 약 <M x="\varepsilon |f|"/>의 반올림 오차가 있고, 이 오차는 <M x="h"/>로 나누어진다.
            </p>}/>
            <Equation x="E(h) \approx \frac{h^2}{6} |f'''(x)| + \frac{\varepsilon |f(x)|}{h}, \qquad E'(h) = 0 \;\Rightarrow\; h^{*} = \left( \frac{3 \varepsilon |f(x)|}{|f'''(x)|} \right)^{1/3}" terms={[
                ["E(h)", t("estimated error of the central difference", "central difference의 오차의 추정값")],
                ["h", t("step of the difference", "차분의 step")],
                ["\\varepsilon", t("relative rounding error, about 2.2 × 10⁻¹⁶ in double precision", "상대 반올림 오차. double precision에서 약 2.2 × 10⁻¹⁶")],
                ["f'''", t("third derivative along the perturbed variable", "바꾸는 변수에 대한 삼계 미분")],
                ["h^{*}", t("step with the smallest estimated error", "오차의 추정값이 가장 작은 step")],
            ]}/>
            <table>
                <caption>{t("Table 2. Relative error of differences for tanh at x = 0.5 in double precision", "표 2. x = 0.5에서 tanh의 차분의 상대 오차. Double precision")}</caption>
                <thead><tr><th><M x="h"/></th>{[1, 2, 4, 5, 6, 8, 10, 12].map((k) => <th key={k}><M x={`10^{-${k}}`}/></th>)}</tr></thead>
                <tbody>
                    <tr><th>forward</th>{["4.7·10⁻²", "4.6·10⁻³", "4.6·10⁻⁵", "4.6·10⁻⁶", "4.6·10⁻⁷", "2.2·10⁻⁹", "2.0·10⁻⁷", "2.7·10⁻⁵"].map((s, i) => <td key={i}>{s}</td>)}</tr>
                    <tr><th>central</th>{["1.2·10⁻³", "1.2·10⁻⁵", "1.2·10⁻⁹", "1.2·10⁻¹¹", "1.9·10⁻¹²", "2.2·10⁻⁹", "2.0·10⁻⁷", "2.7·10⁻⁵"].map((s, i) => <td key={i}>{s}</td>)}</tr>
                </tbody>
            </table>
            <T en={<p>
                For this function <M x="h^{*} \approx 8 \times 10^{-6}"/>, and the measured error is smallest near this value. For larger <M x="h"/> the error of the central difference falls by a factor of 100 when <M x="h"/> is divided by 10, as <M x="h^2"/> predicts, and for small <M x="h"/> it grows like{" "}
                <M x="1/h"/>. At <M x="h^{*}"/> the relative error is of order <M x="\varepsilon^{2/3}"/>, which is about <M x="4 \times 10^{-11}"/> in double precision but only <M x="2 \times 10^{-5}"/> in single precision. The test should therefore run in double precision. For a network with many parameters it is sufficient to compare{" "}
                <M x="\nabla f(x)^{\top} u"/> with the difference along a few random directions <M x="u"/>.
            </p>} ko={<p>
                이 함수에서 <M x="h^{*} \approx 8 \times 10^{-6}"/>이고, 측정한 오차도 이 값 부근에서 가장 작다. <M x="h"/>가 이보다 크면 <M x="h"/>를 1/10로 줄일 때마다 central difference의 오차가 <M x="h^2"/>에서 예상되는 대로 1/100이 된다. <M x="h"/>가 작으면 오차가{" "}
                <M x="1/h"/>에 비례하여 커진다. <M x="h^{*}"/>에서 상대 오차의 크기는 <M x="\varepsilon^{2/3}"/> 정도이며, double precision에서는 약 <M x="4 \times 10^{-11}"/>이지만 single precision에서는 약 <M x="2 \times 10^{-5}"/>에 그친다. 따라서 검증은 double precision으로 해야 한다. 파라미터가 많은 신경망에서는 무작위 방향{" "}
                <M x="u"/> 몇 개에 대해 <M x="\nabla f(x)^{\top} u"/>를 차분과 비교하면 충분하다.
            </p>}/>

            <Algorithm code={`def operation(φ, parents):
    v ← φ(values of the parents)                        # 1
    return node(v, parents, pull = v̄ ↦ v̄ · ∂φ/∂parents)  # 2

def gradient(output):
    order ← nodes that output depends on, parents first # 3
    adjoint[output] ← 1
    for node in reversed(order):
        for parent, part in zip(node.parents, node.pull(adjoint[node])):
            adjoint[parent] ← adjoint[parent] + part    # 4
    return adjoint                                      # 5`} steps={[
                {
                    en: "The graph is recorded while the program runs. Loops and branches of the host language need no special treatment, because only executed operations are recorded.",
                    ko: "프로그램을 실행하면서 그래프를 기록한다. 실행된 연산만 기록하므로 반복문과 분기를 따로 처리하지 않아도 된다.",
                },
                {
                    en: "The node stores a function that multiplies an adjoint by the transposed local derivative. The matrix of the derivative is never formed. For A B with adjoint G the results are G Bᵀ and Aᵀ G. If a value was broadcast to a larger shape, its adjoint is summed over the repeated axes, because each copy is a separate use.",
                    ko: "노드는 adjoint에 국소 미분의 transpose를 곱하는 함수를 저장한다. 국소 미분의 행렬 자체는 만들지 않는다. Adjoint가 G인 A B에서 결과는 G Bᵀ와 Aᵀ G이다. Broadcast로 크기가 늘어난 값은 복사본마다 따로 사용된 것이므로, 반복된 축을 따라 adjoint를 더한다.",
                },
                {
                    en: "A depth-first search gives this order in time proportional to the number of edges. An explicit stack is used, since recursion fails for graphs with many thousands of consecutive operations.",
                    ko: "Depth-first search로 edge의 수에 비례하는 시간에 이 순서를 구한다. 연산이 수천 개 이상 이어진 그래프에서는 재귀 호출이 실패하므로 stack을 직접 사용한다.",
                },
                {
                    en: "The contributions of all children are added. A missing entry counts as 0.",
                    ko: "모든 child에서 온 항을 더한다. 아직 값이 없는 adjoint는 0으로 본다.",
                },
                {
                    en: "The result contains the derivatives by all inputs and by all intermediate values. The values can be released as soon as the sweep has passed them.",
                    ko: "모든 입력과 모든 중간 값에 대한 미분을 얻는다. 값은 역방향 계산이 지나간 뒤 바로 버릴 수 있다.",
                },
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                Figure 1 shows the computational graph of any expression in <M x="x_1, x_2, x_3"/>, with the inputs on the left and the output on the right. The first half of the steps evaluates the values, and the second half computes the adjoints or, in the forward mode, the tangents for one input. The first preset is the example above.
            </p>} ko={<p>
                그림 1은 <M x="x_1, x_2, x_3"/>에 대한 임의의 식의 computational graph를 나타낸다. 왼쪽이 입력이고 오른쪽이 출력이다. Step의 앞쪽 절반에서는 값을 계산하고, 뒤쪽 절반에서는 adjoint를 계산한다. Forward mode에서는 adjoint 대신 한 입력에 대한 tangent를 계산한다. 첫째 식은 앞의 예제와
                같다.
            </p>}/>
            <GraphLab/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Points without a derivative.</strong> The theorem assumes that every elementary operation is differentiable. With the convention <M x="\varphi'(0) = 0"/> for ReLU, the reverse mode applied to{" "}
                    <M x="\max(0, x) - \max(0, -x)"/> gives 0 at <M x="x = 0"/>, although this function equals <M x="x"/> and has the derivative 1. Such points form a set of measure 0, but they are reached by exact zeros, for example in padded inputs.</li>
                <li><strong>Discrete decisions.</strong> The derivative of rounding, of a comparison or of a sampled class is 0 or undefined. The gradient then contains no information about the effect of the decision, and a different estimator is needed.</li>
                <li><strong>Derivative of the program.</strong> The result is the derivative of the executed operations. If a program computes a function by a formula that is numerically unstable, its derivative is unstable too. For <M x="\log(1 + e^{z})"/> with large <M x="z"/>, the exponential overflows and the
                    derivative becomes undefined. The softmax and its cross-entropy are therefore implemented as one operation with the derivative <M x="p - e_y"/>.</li>
                <li><strong>Memory.</strong> The stored activations grow with the depth and the batch size. During training they often require more memory than the parameters.</li>
                <li><strong>Second derivatives.</strong> The Hessian has <M x="n^2"/> entries and cannot be computed at a constant multiple of the cost of <M x="f"/>. Products of the Hessian with a vector can, by applying the forward mode to the program of the gradient (Griewank &amp; Walther, 2008).</li>
            </ul>} ko={<ul>
                <li><strong>미분이 존재하지 않는 점.</strong> 정리는 모든 기본 연산이 미분 가능하다고 가정한다. ReLU에 <M x="\varphi'(0) = 0"/>을 쓰면, <M x="\max(0, x) - \max(0, -x)"/>에 적용한 reverse mode는 <M x="x = 0"/>에서 0을 준다. 그러나 이 함수는{" "}
                    <M x="x"/>와 같으므로 미분은 1이다. 이러한 점의 집합은 measure가 0이지만, padding한 입력처럼 값이 정확히 0이면 실제로 나타난다.</li>
                <li><strong>이산적인 결정.</strong> 반올림, 비교, class의 sampling에 대한 미분은 0이거나 정의되지 않는다. 이때 gradient에는 결정의 영향에 대한 정보가 없으므로 다른 추정 방법이 필요하다.</li>
                <li><strong>프로그램의 미분.</strong> 결과는 실행된 연산의 미분이다. 수치적으로 불안정한 식으로 함수를 계산하면 미분도 불안정하다. <M x="\log(1 + e^{z})"/>에서 <M x="z"/>가 크면 지수 함수에 overflow가 생기고 미분이 정의되지 않는다. 그래서 softmax와
                    cross-entropy는 미분이 <M x="p - e_y"/>인 하나의 연산으로 구현한다.</li>
                <li><strong>메모리.</strong> 저장하는 activation의 양은 depth와 batch size에 비례한다. 학습 중에는 파라미터보다 activation이 더 많은 메모리를 차지하는 경우가 많다.</li>
                <li><strong>이계 미분.</strong> Hessian의 원소는 <M x="n^2"/>개이므로 <M x="f"/>의 계산량의 상수 배로 구할 수 없다. Hessian과 벡터의 곱은 gradient를 계산하는 프로그램에 forward mode를 적용하여 상수 배로 구할 수 있다(Griewank &amp; Walther, 2008).</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/foundations/autodiff.py", code: python}, {path: "document/src/engine/autodiff.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>S. Linnainmaa, <a href="https://doi.org/10.1007/BF01931367">Taylor expansion of the accumulated rounding error</a>, BIT Numerical Mathematics, 1976.</li>
                <li>W. Baur, V. Strassen, <a href="https://doi.org/10.1016/0304-3975(83)90110-X">The complexity of partial derivatives</a>, Theoretical Computer Science, 1983.</li>
                <li>D. E. Rumelhart, G. E. Hinton, R. J. Williams, <a href="https://doi.org/10.1038/323533a0">Learning representations by back-propagating errors</a>, Nature, 1986.</li>
                <li>A. Griewank, <a href="https://doi.org/10.1080/10556789208805505">Achieving logarithmic growth of temporal and spatial complexity in reverse automatic differentiation</a>, Optimization Methods and Software, 1992.</li>
                <li>A. Griewank, A. Walther, <a href="https://doi.org/10.1137/1.9780898717761">Evaluating Derivatives</a>, 2nd ed., SIAM, 2008.</li>
                <li>T. Chen, B. Xu, C. Zhang, C. Guestrin, <a href="https://arxiv.org/abs/1604.06174">Training Deep Nets with Sublinear Memory Cost</a>, 2016.</li>
                <li>A. G. Baydin, B. A. Pearlmutter, A. A. Radul, J. M. Siskind, <a href="https://arxiv.org/abs/1502.05767">Automatic Differentiation in Machine Learning: a Survey</a>, Journal of Machine Learning Research, 2018.</li>
            </ul>
        </>
    )
}

export default Backpropagation
