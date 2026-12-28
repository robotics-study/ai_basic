import {T, useTr} from "../../i18n"
import {Equation, M} from "../../ui/math"
import PageTable from "../../ui/PageTable"

const Vision = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A digital image is an array of numbers. The identity of an object in it depends on the relations between many pixels, and it does not change when the object moves, when the illumination changes or when the background is different, although all of these change the pixel values. Explicit rules on pixel values that cover these variations are not known, so the mapping is learned from examples.
            </p>} ko={<p>
                디지털 이미지는 숫자의 배열이다. 이미지에 있는 물체의 종류는 여러 픽셀 사이의 관계로 정해진다. 물체가 이동하거나 조명 또는 배경이 바뀌면 픽셀 값은 달라지지만 물체의 종류는 그대로이다. 이러한 변화를 모두 포괄하는 픽셀 값에 대한 규칙은 알려져 있지 않으므로, 이미지에서 class로 가는 함수를 예제로부터 학습한다.
            </p>}/>
            <T en={<p>
                A color image of 224 × 224 pixels has about 150,000 input values. A fully connected layer on such an input needs one weight per value and unit, and it treats a shifted object as a new pattern. Convolutional networks use the structure of images: nearby pixels are related, and the same pattern can appear anywhere.
            </p>} ko={<p>
                224 × 224 컬러 이미지는 입력 값이 약 15만 개이다. 여기에 fully connected layer를 쓰면 unit마다 입력 값 수만큼 weight가 필요하고, 위치가 바뀐 물체를 새로운 pattern으로 취급한다. Convolutional network는 가까운 픽셀끼리 관련이 있고 같은 pattern이 어디에나 나타날 수 있다는 이미지의 구조를 이용한다.
            </p>}/>

            <h2>{t("Image Classification", "Image classification")}</h2>
            <Equation x="f_\theta : \mathbb{R}^{C \times H \times W} \to \mathbb{R}^{K}, \qquad \hat y = \operatorname*{arg\,max}_k \; f_\theta(x)_k" terms={[
                ["x", t("input image", "입력 이미지")],
                ["C, H, W", t("number of channels, height and width", "channel 수, 높이, 너비")],
                ["K", t("number of classes", "class의 수")],
                ["\\theta", t("parameters learned from labeled images", "label이 있는 이미지로 학습한 파라미터")],
                ["\\hat y", t("predicted class", "예측한 class")],
            ]}/>
            <T en={<p>
                The function <M x="f_\theta"/> returns one score per class. The parameters are chosen to minimize a loss on labeled images, and the result is
                evaluated by the accuracy, the proportion of correctly classified images, on images that were not used for training. A
                high accuracy applies only to images from the same distribution as the test set.
            </p>} ko={<p>
                함수 <M x="f_\theta"/>는 class마다 score 하나를 출력한다. 파라미터는 label이 있는 이미지에 대한 loss를 최소화하도록 정한다. 학습한 결과는
                학습에 사용하지 않은 이미지에서 올바르게 분류한 비율인 accuracy로 평가한다. 측정한 accuracy는 test set과 같은 분포에서 나온
                이미지에 대해서만 유효하다.
            </p>}/>

            <h2>{t("Two Kinds of Layers", "두 종류의 layer")}</h2>
            <T en={<p>
                The table compares a fully connected layer and a convolutional layer that both map a 224 × 224 color image to 64 maps of the
                same size. The numbers follow from the dimensions: a fully connected layer has one weight for each pair of input and
                output values, and a convolutional layer has one 3 × 3 × 3 kernel per output map.
            </p>} ko={<p>
                표는 224 × 224 컬러 이미지를 같은 크기의 map 64개로 변환하는 fully connected layer와 convolutional layer를 비교한 것이다. 파라미터 수는 차원에서
                계산한다. Fully connected layer는 입력 값과 출력 값의 쌍마다 weight 하나를 가지며, convolutional layer는 출력 map마다 3 × 3 × 3 kernel 하나를
                갖는다.
            </p>}/>
            <table>
                <thead><tr><th></th><th>fully connected</th><th>{t("convolution, 3 × 3 kernels", "convolution, 3 × 3 kernel")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("weights", "weight의 수")}</th><td><M x="150{,}528 \times 3{,}211{,}264 \approx 4.8 \times 10^{11}"/></td><td><M x="64 \times 27 = 1{,}728"/></td></tr>
                    <tr><th>{t("input of one output value", "출력 값 하나가 읽는 입력")}</th><td>{t("whole image", "이미지 전체")}</td><td>{t("3 × 3 pixels", "3 × 3 픽셀")}</td></tr>
                    <tr><th>{t("translated input", "평행이동한 입력")}</th><td>{t("unrelated output", "출력 사이에 정해진 관계가 없음")}</td><td>{t("translated output, except at the border", "경계를 제외하고 같은 양만큼 평행이동한 출력")}</td></tr>
                    <tr><th>{t("size of the image", "이미지의 크기")}</th><td>{t("fixed", "고정")}</td><td>{t("arbitrary", "임의")}</td></tr>
                </tbody>
            </table>
            <T en={<p>
                A single 3 × 3 kernel detects only local patterns such as edges. In a network of several layers, each layer combines the
                patterns found by the preceding one, and the region of the image that influences a unit grows with depth. The first page derives
                the convolutional layer and its gradient, computes the receptive field, and shows every activation of a trained digit classifier. The
                second page compares the published architectures and treats the reuse of trained networks.
            </p>} ko={<p>
                3 × 3 kernel 하나는 edge와 같은 국소 패턴만 검출한다. 여러 layer로 이루어진 신경망에서는 각 layer가 이전 layer에서 찾은 패턴을
                결합하며, unit에 영향을 주는 이미지 영역은 layer가 깊어질수록 넓어진다. 첫 페이지에서는
                convolutional layer와 그 gradient를 유도하고 receptive field를 계산하며, 학습한 숫자 분류
                모델의 모든 activation을 그림으로 나타낸다. 두 번째 페이지에서는 발표된 architecture를 비교하고 학습한 신경망을 다시 사용하는 방법을 다룬다.
            </p>}/>

            <h2>{t("Position and Shape", "위치와 형태")}</h2>
            <T en={<p>
                A robot needs more than one class per image. Object detection returns a class and a bounding box for each object, and segmentation returns a class for
                each pixel or a mask for each object. Both keep the convolutional layers of a classifier and replace its last part. They
                differ in the loss, because most positions of an image contain only background, and in the measure, which is based on the overlap of regions.
            </p>} ko={<p>
                로봇에는 이미지마다 class 하나보다 더 많은 정보가 필요하다. Object detection은 물체마다 class와 bounding box를 출력하고, segmentation은 픽셀별
                class나 물체별 mask를 출력한다. 두 방법 모두 classifier의 convolutional layer를 그대로 사용하고 마지막 부분을 바꾼다. 이미지의 대부분은 배경이므로 loss가 다르며,
                평가 지표는 영역이 겹치는 정도를 사용한다.
            </p>}/>

            <PageTable section="vision" questions={{
                "cnn": {en: "How does convolution classify images with few parameters?", ko: "Convolution은 적은 파라미터로 이미지를 어떻게 분류하는가?"},
                "cnn-architectures": {en: "What do kernel size, depth and grouping cost, and when can trained weights be reused?", ko: "Kernel 크기, depth, group은 비용을 어떻게 바꾸며, 학습한 weight는 언제 다시 사용할 수 있는가?"},
                "object-detection": {en: "How does a network return an unknown number of objects with their positions?", ko: "신경망은 개수를 모르는 물체들과 그 위치를 어떻게 출력하는가?"},
                "segmentation": {en: "How does a network assign a class to every pixel without losing the edges?", ko: "신경망은 경계를 잃지 않고 모든 픽셀에 class를 어떻게 부여하는가?"},
            }}/>
        </>
    )
}

export default Vision
