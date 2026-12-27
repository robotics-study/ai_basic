import {T, useTr} from "../../i18n"
import {Equation} from "../../ui/math"
import PageTable from "../../ui/PageTable"

const Vision = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A colour image of 224 × 224 pixels has about 150,000 input values. A fully connected layer on such an input needs one weight per value and unit, and it treats a shifted object as a new pattern. Convolutional networks use the structure of images: nearby pixels are related, and the same pattern can appear anywhere.
            </p>} ko={<p>
                224 × 224 컬러 이미지는 입력 값이 약 15만 개이다. 여기에 fully connected layer를 쓰면 unit마다 입력 값 수만큼 weight가 필요하고, 위치가 바뀐 물체를 새로운 pattern으로 취급한다. Convolutional network는 가까운 픽셀끼리 관련이 있고 같은 pattern이 어디에나 나타날 수 있다는 이미지의 구조를 이용한다.
            </p>}/>

            <h2>{t("Image Classification", "Image classification")}</h2>
            <Equation x="f_\theta : \mathbb{R}^{C \times H \times W} \to \mathbb{R}^{K}, \qquad \hat y = \operatorname*{arg\,max}_k \; f_\theta(x)_k" terms={[
                ["x", t("input image", "입력 이미지")],
                ["C, H, W", t("number of channels, height and width", "channel 수, 높이, 너비")],
                ["K", t("number of classes", "class의 수")],
                ["\\theta", t("parameters learned from labelled images", "label이 있는 이미지로 학습한 파라미터")],
                ["\\hat y", t("predicted class", "예측한 class")],
            ]}/>
            <T en={<p>
                The page derives the convolutional layer from parameter sharing and local connectivity, computes the receptive field and shows every activation of a trained digit classifier.
            </p>} ko={<p>
                이 페이지에서는 parameter sharing과 local connectivity로 convolutional layer를 유도하고 receptive field를 계산한다. 학습한 숫자 분류 모델의 모든 activation을 그림으로 나타낸다.
            </p>}/>

            <PageTable section="vision" questions={{
                "cnn": {en: "How does a network classify images with few parameters?", ko: "적은 파라미터로 이미지를 어떻게 분류하는가?"},
            }}/>
        </>
    )
}

export default Vision
