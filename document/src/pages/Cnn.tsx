import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import CnnLab from "../views/CnnLab"
import python from "../../../python/ai/vision/cnn.py?raw"
import typescript from "../engine/cnn.ts?raw"

const Cnn = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A convolutional neural network (CNN) is a feedforward network in which at least one layer computes a discrete
                convolution instead of a general matrix product (LeCun et al., 1998). This page defines the convolution and pooling
                operations, derives the receptive field, and examines a network with 9,098 parameters trained on MNIST. The network
                attains an accuracy of 98.4% on the 10,000 test images.
            </p>} ko={<p>
                CNN(convolutional neural network)은 하나 이상의 layer에서 일반적인 행렬곱 대신 이산 convolution을 계산하는 feedforward
                신경망이다(LeCun et al., 1998). 이 페이지에서는 convolution과 pooling 연산을 정의하고 receptive field를 유도한 뒤, MNIST로
                학습한 파라미터 9,098개의 신경망을 분석한다. 이 신경망의 정확도는 테스트 이미지 10,000장에서 98.4%이다.
            </p>}/>

            <h2>{t("Parameter Sharing and Local Connectivity", "Parameter sharing과 local connectivity")}</h2>
            <T en={<p>
                Consider a layer that maps a 28×28 image to 8 maps of the same size. A fully connected layer requires{" "}
                <M x="784 \times 6272 + 6272 = 4{,}923{,}520"/> parameters. A convolutional layer with 3×3 kernels requires{" "}
                <M x="8 \times (3 \times 3 + 1) = 80"/>. The reduction follows from two constraints. Under local connectivity, each output
                depends only on a 3×3 neighbourhood of the input. Under parameter sharing, all spatial positions use the same kernel. Both
                constraints encode assumptions about images: nearby pixels are strongly correlated, and the statistics of local patterns
                do not depend on position.
            </p>} ko={<p>
                28×28 이미지를 같은 크기의 map 8개로 변환하는 layer를 생각하자. Fully connected layer에는{" "}
                <M x="784 \times 6272 + 6272 = 4{,}923{,}520"/>개의 파라미터가 필요하다. 3×3 kernel을 쓰는 convolutional layer에는{" "}
                <M x="8 \times (3 \times 3 + 1) = 80"/>개가 필요하다. 이 차이는 두 가지 제약에서 나온다. Local connectivity는 각 출력이
                입력의 3×3 이웃에만 의존한다는 제약이고, parameter sharing은 모든 위치가 같은 kernel을 사용한다는 제약이다. 두 제약은
                이미지에 대한 가정을 나타낸다. 인접한 픽셀은 상관이 크며, 국소 패턴의 통계적 성질은 위치에 의존하지 않는다는 가정이다.
            </p>}/>

            <h2>{t("Convolution", "Convolution")}</h2>
            <T en={<p>For an input with <M x="C"/> maps, a layer with 3×3 kernels, unit stride and zero padding computes</p>}
               ko={<p>입력 map이 <M x="C"/>개일 때, 3×3 kernel, stride 1, zero padding을 쓰는 layer는 다음을 계산한다.</p>}/>
            <Equation x="y_{o,r,c} = b_o + \sum_{i=1}^{C} \sum_{u=-1}^{1} \sum_{v=-1}^{1} w_{o,i,u,v}\; x_{i,\,r+u,\,c+v}" terms={[
                ["y_{o,r,c}", t("output of kernel o at row r, column c", "o번 kernel의 r행 c열 출력")],
                ["x_{i,r,c}", t("input map i at row r, column c, defined as 0 outside the image", "i번 입력 map의 r행 c열 값. 이미지 바깥에서는 0으로 정의한다")],
                ["w_{o,i,u,v}", t("weight of kernel o for input map i at offset (u, v)", "o번 kernel이 i번 입력 map의 offset (u, v)에 적용하는 weight")],
                ["b_o", t("bias of kernel o", "o번 kernel의 bias")],
                ["C", t("number of input maps", "입력 map의 개수")],
                ["u, v", t("row and column offsets within the kernel", "kernel 내부의 행, 열 offset")],
            ]}/>
            <T en={<>
                <p>
                    The operation is a cross-correlation in the terminology of signal processing, since the kernel is not reflected. The
                    distinction has no effect on expressiveness because the kernel is learned. The output of one kernel over all positions
                    is called a feature map.
                </p>
                <p>
                    The weights carry no position index, so the layer is translation equivariant. Away from the boundary, translating the
                    input by <M x="(a, b)"/> translates every feature map by <M x="(a, b)"/>. Each convolution is followed by the rectified
                    linear unit <M x="\operatorname{ReLU}(y) = \max(0, y)"/>. The nonlinearity is necessary, because the composition of two
                    linear convolutions is again a linear convolution.
                </p>
            </>} ko={<>
                <p>
                    Kernel을 뒤집지 않으므로 신호 처리의 용어로는 cross-correlation에 해당한다. Kernel은 학습으로 정해지기 때문에 이 차이는
                    표현력에 영향을 주지 않는다. Kernel 하나를 모든 위치에 적용한 출력을 feature map이라고 한다.
                </p>
                <p>
                    Weight에는 위치를 나타내는 index가 없으므로 이 layer는 translation equivariant하다. 경계를 제외하면, 입력을{" "}
                    <M x="(a, b)"/>만큼 평행이동할 때 모든 feature map도 <M x="(a, b)"/>만큼 평행이동한다. 각 convolution 뒤에는{" "}
                    <M x="\operatorname{ReLU}(y) = \max(0, y)"/>를 적용한다. 선형 convolution 두 개의 합성은 다시 선형 convolution이므로
                    비선형 함수가 필요하다.
                </p>
            </>}/>

            <h2>{t("Pooling and Receptive Field", "Pooling과 receptive field")}</h2>
            <T en={<p>
                Max pooling replaces each non-overlapping 2×2 block by its maximum. It halves the spatial resolution and reduces the
                sensitivity of the output to small translations. The receptive field of a unit is the set of input pixels on which its value
                depends. Its width satisfies the recurrence
            </p>} ko={<p>
                Max pooling은 서로 겹치지 않는 2×2 블록을 각 블록의 최댓값으로 대체한다. 공간 해상도는 절반이 되고, 작은 평행이동에 대한 출력의 sensitivity가 낮아진다. 어떤
                unit의 값이 의존하는 입력 픽셀의 집합을 receptive field라고 하며, 그 폭은 다음 점화식을 따른다.
            </p>}/>
            <Equation x="R_l = R_{l-1} + (k_l - 1)\, J_{l-1}, \qquad J_l = J_{l-1}\, s_l, \qquad R_0 = J_0 = 1" terms={[
                ["R_l", t("width of the receptive field after layer l, in input pixels", "l번째 layer 이후 receptive field의 폭(입력 픽셀 단위)")],
                ["J_l", t("spacing between adjacent units of layer l, in input pixels", "l번째 layer에서 인접한 두 unit의 간격(입력 픽셀 단위)")],
                ["k_l", t("kernel or block size of layer l", "l번째 layer의 kernel 또는 블록 크기")],
                ["s_l", t("stride of layer l", "l번째 layer의 stride")],
            ]}/>
            <T en={<p>
                For the network considered here, the widths after the four layers (convolution, pooling, convolution, pooling) are 3, 4, 8 and
                10. A linear classifier maps the final <M x="16 \times 7 \times 7 = 784"/> activations to ten class scores.
            </p>} ko={<p>
                이 페이지의 신경망에서 네 layer(convolution, pooling, convolution, pooling)를 지난 뒤의 폭은 차례로 3, 4, 8, 10이다. 마지막{" "}
                <M x="16 \times 7 \times 7 = 784"/>개의 activation은 linear classifier를 거쳐 열 개의 class score가 된다.
            </p>}/>

            <h2>{t("Training Objective", "학습 목적함수")}</h2>
            <T en={<p>The parameters minimise the mean cross-entropy between the softmax distribution and the labels. For one image,</p>}
               ko={<p>파라미터는 softmax 분포와 label 사이의 평균 cross-entropy를 최소화하도록 학습한다. 이미지 한 장에 대한 식은 다음과 같다.</p>}/>
            <Equation x="p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}, \qquad L = -\log p_y, \qquad \frac{\partial L}{\partial z_k} = p_k - \mathbb{1}[k = y]" terms={[
                ["z_k", t("score of class k", "class k의 score")],
                ["p_k", t("predicted probability of class k", "class k의 예측 확률")],
                ["j", t("summation index over the ten classes", "열 개의 class에 대한 합의 index")],
                ["y", t("correct class", "정답 class")],
                ["L", t("loss", "loss")],
                ["\\mathbb{1}[k = y]", t("indicator, 1 if k = y and 0 otherwise", "indicator function. k = y이면 1, 그렇지 않으면 0")],
            ]}/>
            <T en={<p>
                Because a kernel weight is applied at every position, its gradient is the sum of the gradients over positions. Max pooling
                propagates the gradient only to the maximal element of each block. The network was trained for 4 epochs with Adam, a batch size
                of 64, and a learning rate decreasing linearly from <M x="2 \times 10^{-3}"/> to 0. Each batch was translated by up to two
                pixels in each direction as data augmentation.
            </p>} ko={<p>
                Kernel의 weight는 모든 위치에 적용되므로, 그 gradient는 위치별 gradient의 합이다. Max pooling은 각 블록의 최대 원소에만 gradient를 전파한다.
                학습에는 Adam을 사용했으며 4 epoch, batch size 64, learning rate는 <M x="2 \times 10^{-3}"/>에서 0까지 선형으로 감소시켰다.
                Data augmentation으로 각 batch를 가로와 세로로 최대 두 픽셀 평행이동했다.
            </p>}/>

            <Algorithm code={`def cnn(x):
    for layer in 1, 2:
        a ← conv(x, W, b) with zero padding       # 1
        a ← max(0, a)                             # 2
        x ← maximum of each 2 × 2 block of a      # 3
    z ← W_fcᵀ flatten(x) + b_fc                   # 4
    return softmax(z)`} steps={[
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
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                Figure 1 shows the activations of the trained network for the given input. Selecting a unit marks the region of the preceding
                layer on which it depends. For a convolutional unit, the numerical evaluation of the sum above is also displayed. A drawn digit
                is rescaled and centred by its centre of mass, following the preprocessing of MNIST.
            </p>} ko={<p>
                그림 1은 주어진 입력에 대한 신경망의 activation이다. Unit을 선택하면 그 unit이 의존하는 이전 layer의 영역이 표시된다.
                Convolutional layer의 unit이면 위 합을 실제 수치로 계산한 과정도 함께 표시된다. 직접 그린 숫자는 MNIST의 전처리 방식에 따라
                크기를 조정하고 무게중심을 중앙에 맞춘 뒤 입력한다.
            </p>}/>
            <CnnLab/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                The linear classifier fixes the size of the input, and the architecture has no representation of temporal order. It is therefore
                not directly applicable to sequences of variable length. In addition, accuracy on MNIST does not transfer to inputs drawn from a
                different distribution, such as digits with a frame or a textured background. Recurrent networks, treated on the next page,
                address the first limitation.
            </p>} ko={<p>
                Linear classifier 때문에 입력의 크기가 고정되며, 구조상 시간적 순서를 표현하지 않는다. 따라서 길이가 가변적인 sequence에는 직접
                적용할 수 없다. 또한 MNIST에서 측정한 정확도는 테두리나 무늬 배경이 있는 숫자처럼 분포가 다른 입력에서는 유지되지 않는다.
                첫 번째 한계를 다루는 recurrent neural network는 다음 페이지에서 설명한다.
            </p>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/vision/cnn.py", code: python}, {path: "document/src/engine/cnn.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, <a href="https://doi.org/10.1109/5.726791">Gradient-based learning applied to document recognition</a>, Proceedings of the IEEE, 1998.</li>
                <li>A. Krizhevsky, I. Sutskever, G. E. Hinton, <a href="https://doi.org/10.1145/3065386">ImageNet classification with deep convolutional neural networks</a>, Communications of the ACM, 2017 (NeurIPS 2012).</li>
                <li>M. D. Zeiler, R. Fergus, <a href="https://arxiv.org/abs/1311.2901">Visualizing and Understanding Convolutional Networks</a>, 2013.</li>
            </ul>
        </>
    )
}

export default Cnn
