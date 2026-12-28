import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Definition, Example, Proof, Theorem} from "../ui/Statement"
import DetectionLab from "../views/DetectionLab"
import python from "../../../python/ai/vision/detection.py?raw"
import typescript from "../engine/detection.ts?raw"

const ObjectDetection = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A classifier assigns one class to a whole image. A robot that grasps an object or avoids it also needs the position, and an image usually contains several objects. Object detection returns a list of objects, each with a class, a score and a bounding box. The difficulty lies in the output: the number of objects is
                unknown, their order has no meaning, and nearly all regions of an image contain none. This page defines how boxes are compared and how a list of detections is evaluated, and derives the parts of a detector that follow from these difficulties.
            </p>} ko={<p>
                Classifier는 이미지 전체에 class 하나를 부여한다. 물체를 잡거나 피하는 로봇에는 물체의 위치도 필요하며, 이미지에는 보통 여러 물체가 있다. Object detection은 물체마다 class, score, bounding box를 갖는 목록을 출력한다. 어려움은 출력의 형태에 있다. 물체의 수를 미리 알 수 없고, 순서에는 의미가 없으며, 이미지의 거의 모든
                영역에는 물체가 없다. 이 페이지에서는 box를 비교하는 방법과 detection 목록을 평가하는 방법을 정의하고, 위 어려움에서 비롯되는 detector의 구성 요소를 유도한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <Equation x="f_\theta(x) = \{ (c_i, s_i, b_i) \}_{i=1}^{m}, \qquad c_i \in \{1, \dots, K\}, \quad s_i \in [0, 1], \quad b_i = (x_1, y_1, x_2, y_2) \in \mathbb{R}^4" terms={[
                ["x", t("input image", "입력 이미지")],
                ["f_\\theta", t("detector with the parameters θ", "파라미터가 θ인 detector")],
                ["m", t("number of detections, which depends on the image", "detection의 수. 이미지에 따라 다르다")],
                ["c_i, s_i", t("class and score of detection i", "i번째 detection의 class와 score")],
                ["b_i", t("bounding box, given by its left, top, right and bottom sides in pixels", "bounding box. 왼쪽, 위, 오른쪽, 아래 변의 픽셀 좌표로 나타낸다")],
                ["K", t("number of classes", "class의 수")],
            ]}/>
            <T en={<p>
                For training, images are given with the set of true pairs of class and box. An ideal detector returns each true object once, with a box close to the true one, and nothing else.
            </p>} ko={<p>
                학습에는 각 이미지와 그 이미지의 정답 class와 box의 집합이 주어진다. 이상적인 detector는 각 물체를 정답에 가까운 box로 한 번씩만 출력하고, 다른 것은 출력하지 않는다.
            </p>}/>

            <h2>Intersection over Union</h2>
            <Equation x="\operatorname{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|}" terms={[
                ["A, B", t("two boxes, as sets of points", "두 box. 점의 집합으로 본다")],
                ["|\\cdot|", t("area", "넓이")],
            ]}/>
            <T en={<p>
                The intersection of two boxes is the box between the larger of the left and top sides and the smaller of the right and bottom sides, and it is empty if one of these differences is negative. IoU lies in <M x="[0, 1]"/> and equals 1 only for identical boxes. Translating or scaling both boxes together changes both areas by
                the same factor, so the value does not depend on the size of the object. An error of three pixels therefore counts more for a small object than for a large one.
            </p>} ko={<p>
                두 box의 교집합은 왼쪽 변과 위쪽 변은 큰 값, 오른쪽 변과 아래쪽 변은 작은 값으로 이루어진 box이며, 이 차이 중 하나가 음수이면 공집합이다. IoU는 <M x="[0, 1]"/>에 있고 두 box가 같을 때만 1이다. 두 box를 함께 평행이동하거나 확대하면 두 넓이가 같은 비율로 변하므로 값은 물체의 크기에 의존하지 않는다. 따라서 3 픽셀의 오차는
                큰 물체보다 작은 물체에서 IoU를 더 많이 낮춘다.
            </p>}/>
            <Example title={t("shifted boxes", "평행이동한 box")}>
                <T en={<p>
                    Let <M x="A = (0, 0, 10, 10)"/>. For <M x="B = (5, 0, 15, 10)"/> the intersection is 50 and the union <M x="100 + 100 - 50 = 150"/>, so IoU is <M x="\tfrac13"/>. For a shift of 5 in both directions the intersection is 25 and IoU is <M x="\tfrac{25}{175} = 0.143"/>. Let <M x="\epsilon"/> be a diagonal shift as a fraction of the side. IoU equals 0.5 if{" "}
                    <M x="(1-\epsilon)^2 = \tfrac12 (2 - (1-\epsilon)^2)"/>, that is for <M x="\epsilon = 1 - \sqrt{2/3} = 0.184"/>. The common threshold of 0.5 thus accepts an error of 18% of the side in both directions.
                </p>} ko={<p>
                    <M x="A = (0, 0, 10, 10)"/>이라 하자. <M x="B = (5, 0, 15, 10)"/>이면 교집합은 50, 합집합은 <M x="100 + 100 - 50 = 150"/>이므로 IoU는 <M x="\tfrac13"/>이다. 두 방향으로 5씩 이동하면 교집합은 25이고 IoU는 <M x="\tfrac{25}{175} = 0.143"/>이다. 대각선 방향으로 변 길이의 <M x="\epsilon"/>배만큼 이동했을 때
                    IoU가 0.5가 되는 조건은 <M x="(1-\epsilon)^2 = \tfrac12 (2 - (1-\epsilon)^2)"/>이고, <M x="\epsilon = 1 - \sqrt{2/3} = 0.184"/>이다. 흔히 쓰는 threshold 0.5는 두 방향 모두 변 길이의 18%에 해당하는 오차까지 허용한다.
                </p>}/>
            </Example>
            <T en={<p>
                <M x="-\log \operatorname{IoU}"/> can be used as a training loss for boxes (Yu et al., 2016), and it is the loss of the detector on this page. It has one defect. If the boxes do not overlap, IoU is 0 for all small changes of the box, and its gradient is 0. The generalized IoU of Rezatofighi et al. (2019) subtracts the empty part of the smallest box{" "}
                <M x="C"/> that contains both, <M x="\operatorname{GIoU} = \operatorname{IoU} - |C \setminus (A \cup B)| / |C|"/>. For <M x="B = (12, 0, 22, 10)"/> and <M x="(20, 0, 30, 10)"/> the IoU with <M x="A"/> is 0 in both cases, and GIoU is <M x="-0.09"/> and <M x="-0.33"/>, so moving closer reduces the loss.
            </p>} ko={<p>
                <M x="-\log \operatorname{IoU}"/>는 box에 대한 학습 loss로 사용할 수 있으며(Yu et al., 2016), 이 페이지의 detector도 이 loss를 사용한다. 단점은 두 box가 겹치지 않으면 box를 조금 바꾸어도 IoU가 계속 0이어서 gradient가 0이라는 것이다. Rezatofighi et al.(2019)의 generalized IoU는 두 box를 모두 포함하는 가장 작은 box{" "}
                <M x="C"/>에서 비어 있는 부분을 뺀다. 즉 <M x="\operatorname{GIoU} = \operatorname{IoU} - |C \setminus (A \cup B)| / |C|"/>이다. <M x="B"/>가 <M x="(12, 0, 22, 10)"/>일 때와 <M x="(20, 0, 30, 10)"/>일 때 <M x="A"/>와의 IoU는 모두 0이지만, GIoU는 <M x="-0.09"/>와 <M x="-0.33"/>이므로 가까워지면 loss가 줄어든다.
            </p>}/>

            <h2>Average Precision</h2>
            <T en={<p>
                A detector is evaluated for one class at a time, on all test images together. The detections are sorted by score. In this order, a detection is a true positive if its IoU with a true box of the class in the same image, which no earlier detection has claimed, is at least a threshold <M x="\tau"/>. All others are false positives. A second detection
                of the same object therefore counts as an error (Everingham et al., 2010).
            </p>} ko={<p>
                Detector는 모든 test 이미지에 대해 class별로 평가한다. 먼저 detection을 score 순으로 정렬한다. 이 순서대로, 같은 이미지에서 앞선 detection에 배정되지 않은 같은 class의 정답 box와의 IoU가 threshold <M x="\tau"/> 이상이면 true positive이고, 나머지는 모두 false positive이다. 따라서 같은 물체를 두 번째로 검출한
                detection은 오류로 계산된다(Everingham et al., 2010).
            </p>}/>
            <Definition title={t("average precision", "average precision")}>
                <T en={<p>
                    Let <M x="\mathrm{TP}_n"/> be the number of true positives among the <M x="n"/> detections with the highest scores, and <M x="G"/> the number of true objects.
                </p>} ko={<p>
                    <M x="\mathrm{TP}_n"/>을 score가 높은 순서로 <M x="n"/>개의 detection 중 true positive의 수, <M x="G"/>를 정답 물체의 수라 하자.
                </p>}/>
                <Equation x="P_n = \frac{\mathrm{TP}_n}{n}, \qquad R_n = \frac{\mathrm{TP}_n}{G}, \qquad \mathrm{AP} = \sum_{n} (R_n - R_{n-1}) \max_{n' \ge n} P_{n'}" terms={[
                    ["P_n", t("precision: proportion of the first n detections that are correct", "precision. 처음 n개의 detection 중 맞은 비율")],
                    ["R_n", t("recall: proportion of the objects that the first n detections find, with R₀ = 0", "recall. 처음 n개의 detection이 찾은 물체의 비율. R₀ = 0이다")],
                    ["\\mathrm{AP}", t("average precision, the area under the interpolated precision-recall curve", "average precision. interpolated precision-recall curve 아래의 넓이")],
                    ["\\max_{n' \\ge n} P_{n'}", t("interpolated precision: the best precision at this recall or a higher one", "interpolated precision. 이 recall 이상에서 얻을 수 있는 가장 높은 precision")],
                ]}/>
            </Definition>
            <T en={<p>
                Only true positives increase the recall, so AP is the sum over the found objects of the interpolated precision, divided by <M x="G"/>. An object that is never found contributes 0. AP uses the order of the scores and not their values. The mean over the classes is called mAP. The COCO data set (Lin et al., 2014)
                additionally averages over the thresholds <M x="\tau = 0.5, 0.55, \dots, 0.95"/>. This average is written AP, and the values at single thresholds AP₅₀ and AP₇₅.
            </p>} ko={<p>
                Recall은 true positive에서만 증가하므로, AP는 찾은 물체마다 interpolated precision을 더하여 <M x="G"/>로 나눈 값이다. 끝까지 찾지 못한 물체의 기여는 0이다. AP는 score의 값이 아니라 순서만 사용한다. Class에 대한 평균을 mAP라고 한다. COCO dataset(Lin et al., 2014)에서는 threshold{" "}
                <M x="\tau = 0.5, 0.55, \dots, 0.95"/>에 대해서도 평균하며, 이 값을 AP, 한 threshold에서의 값을 AP₅₀, AP₇₅로 표기한다.
            </p>}/>
            <Example title={t("average precision by hand", "average precision의 계산")}>
                <T en={<p>There are <M x="G = 3"/> objects and five detections, whose first, third and fifth are correct.</p>}
                   ko={<p>물체는 <M x="G = 3"/>개이고 detection은 다섯 개이며, 첫째, 셋째, 다섯째가 맞다고 하자.</p>}/>
                <table>
                    <thead><tr><th>n</th><th>score</th><th/><th><M x="\mathrm{TP}_n"/></th><th><M x="P_n"/></th><th><M x="R_n"/></th><th><M x="\max_{n' \ge n} P_{n'}"/></th></tr></thead>
                    <tbody>
                        <tr><th>1</th><td>0.9</td><td>{t("true", "맞음")}</td><td>1</td><td>1</td><td>1/3</td><td>1</td></tr>
                        <tr><th>2</th><td>0.8</td><td>{t("false", "틀림")}</td><td>1</td><td>1/2</td><td>1/3</td><td>2/3</td></tr>
                        <tr><th>3</th><td>0.7</td><td>{t("true", "맞음")}</td><td>2</td><td>2/3</td><td>2/3</td><td>2/3</td></tr>
                        <tr><th>4</th><td>0.6</td><td>{t("false", "틀림")}</td><td>2</td><td>1/2</td><td>2/3</td><td>3/5</td></tr>
                        <tr><th>5</th><td>0.5</td><td>{t("true", "맞음")}</td><td>3</td><td>3/5</td><td>1</td><td>3/5</td></tr>
                    </tbody>
                </table>
                <T en={<p>
                    <M x="\mathrm{AP} = \tfrac13 (1 + \tfrac23 + \tfrac35) = 0.756"/>. If the detector stopped after the third detection, the last object would contribute 0 and AP would fall to 0.556. False positives with low scores reduce AP little, so detections are kept down to a small score for the evaluation.
                </p>} ko={<p>
                    <M x="\mathrm{AP} = \tfrac13 (1 + \tfrac23 + \tfrac35) = 0.756"/>이다. 셋째 detection까지만 출력하면 마지막 물체의 기여가 0이 되어 AP는 0.556으로 낮아진다. Score가 낮은 false positive는 AP를 거의 낮추지 않으므로, 평가할 때는 score가 작은 detection도 남겨 둔다.
                </p>}/>
            </Example>

            <h2>{t("Prediction at Many Locations", "여러 위치에서의 예측")}</h2>
            <T en={<p>
                A network with a fixed output size cannot return a list of variable length. Most detectors predict at a fixed, large set of candidates and let each decide whether it belongs to an object. A convolutional network does this at low cost, because its last feature map holds one vector per position. Two choices of candidates are common.
            </p>} ko={<p>
                출력의 크기가 고정된 신경망은 길이가 변하는 목록을 직접 출력할 수 없다. 대부분의 detector는 고정된 많은 후보 각각에 대해 물체에 해당하는지를 예측한다. Convolutional network의 마지막 feature map에는 위치마다 벡터가 하나씩 있으므로 이 계산의 비용이 작다. 후보를 정하는 방법은 크게 두 가지이다.
            </p>}/>
            <h3>{t("Anchors", "Anchor")}</h3>
            <T en={<p>
                An anchor is a reference box of a given size and aspect ratio, centered at a position of the feature map. Faster R-CNN (Ren et al., 2015) places nine anchors at each position, with three areas and three aspect ratios, and predicts the difference to the anchor:
            </p>} ko={<p>
                Anchor는 크기와 가로세로 비율이 정해진 기준 box이며, feature map의 각 위치를 중심으로 놓는다. Faster R-CNN(Ren et al., 2015)은 위치마다 세 가지 넓이와 세 가지 비율로 anchor 아홉 개를 놓고, anchor와의 차이를 예측한다.
            </p>}/>
            <Equation x="t_x = \frac{x - x_a}{w_a}, \quad t_y = \frac{y - y_a}{h_a}, \quad t_w = \log \frac{w}{w_a}, \quad t_h = \log \frac{h}{h_a}" terms={[
                ["x, y, w, h", t("center, width and height of the box", "box의 중심, 너비, 높이")],
                ["x_a, y_a, w_a, h_a", t("center, width and height of the anchor", "anchor의 중심, 너비, 높이")],
                ["t_x, \\dots, t_h", t("values that the network predicts", "신경망이 예측하는 값")],
            ]}/>
            <T en={<p>
                The four values do not change if the object and the anchor are scaled together, and the logarithm makes every predicted width positive. For the anchor <M x="(40, 40, 32, 32)"/> and the box <M x="(44, 36, 48, 24)"/> they are <M x="(0.125, -0.125, 0.405, -0.288)"/>. In training, an anchor is positive if its IoU with a true box exceeds 0.7, or if it is the best anchor of
                that box, negative below 0.3 for all boxes, and otherwise ignored. The spacing of the anchors limits the IoU that can be reached.
            </p>} ko={<p>
                물체와 anchor를 함께 확대해도 네 값은 변하지 않으며, 로그를 사용하므로 예측한 너비는 항상 양수이다. Anchor <M x="(40, 40, 32, 32)"/>와 box <M x="(44, 36, 48, 24)"/>에서는 <M x="(0.125, -0.125, 0.405, -0.288)"/>이다. 학습할 때 정답 box와의 IoU가 0.7보다 크거나 그 box에 대해 가장 좋은 anchor이면 positive, 모든 정답
                box와의 IoU가 0.3보다 작으면 negative로 두고, 나머지는 무시한다. 도달할 수 있는 IoU는 anchor의 간격에 의해 제한된다.
            </p>}/>
            <Theorem title={t("spacing of anchors", "anchor의 간격")}>
                <T en={<p>
                    Let square anchors of side <M x="w"/> be centered on a grid with spacing <M x="s \le 2w"/>. Every square box of side <M x="w"/> with its center inside the grid has an anchor with
                </p>} ko={<p>
                    한 변이 <M x="w"/>인 정사각형 anchor의 중심이 간격 <M x="s \le 2w"/>인 격자에 있다고 하자. 중심이 격자 안에 있고 한 변이 <M x="w"/>인 모든 정사각형 box에 대해 다음을 만족하는 anchor가 있다.
                </p>}/>
                <Equation x="\operatorname{IoU} \ge \frac{q}{2 - q}, \qquad q = \left( 1 - \frac{s}{2w} \right)^{\!2}" terms={[
                    ["s", t("stride of the feature map, in input pixels", "feature map의 stride(입력 픽셀 단위)")],
                    ["w", t("side of the anchor and of the box", "anchor와 box의 한 변의 길이")],
                    ["q", t("smallest intersection with the nearest anchor, as a fraction of the area", "가장 가까운 anchor와의 교집합의 최솟값. 넓이에 대한 비율이다")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The nearest grid point differs from the center of the box by at most <M x="s/2"/> along each axis. The intersection is therefore at least <M x="(w - s/2)^2 = q w^2"/>. IoU equals <M x="I/(2w^2 - I)"/> for the intersection <M x="I"/>, which increases in <M x="I"/>. Equality holds if the center lies in the middle of four grid points.
                </p>} ko={<p>
                    가장 가까운 격자점과 box의 중심은 각 축에서 많아야 <M x="s/2"/>만큼 떨어져 있다. 따라서 교집합은 <M x="(w - s/2)^2 = q w^2"/> 이상이다. 교집합이 <M x="I"/>이면 IoU는 <M x="I/(2w^2 - I)"/>이고 <M x="I"/>에 대해 증가한다. Box의 중심이 격자점 네 개의 한가운데에 있으면 등호가 성립한다.
                </p>}/>
            </Proof>
            <T en={<p>
                With a stride of 16, an anchor of exactly the right size, 32 pixels, guarantees only an IoU of 0.39, and one of 128 pixels guarantees 0.78. Small objects need feature maps with a small stride. Deep layers with rich features have a large stride, and a feature pyramid network (Lin et al., 2017a) resolves this conflict. It enlarges the deepest
                map step by step by a factor of 2 and adds the encoder map of the same size after a 1×1 convolution. Each level then predicts objects of one range of sizes.
            </p>} ko={<p>
                Stride가 16이면 크기가 정확히 같은 32 픽셀 anchor에서도 보장되는 IoU는 0.39이고, 128 픽셀에서는 0.78이다. 따라서 작은 물체에는 stride가 작은 feature map이 필요하다. 그러나 표현력이 높은 깊은 layer는 stride가 크다. Feature pyramid network(Lin et al., 2017a)는 가장 깊은 map을 두 배씩 확대하면서 같은 크기의 앞쪽 map에 1×1
                convolution을 적용해 더함으로써 이 문제를 해결한다. 각 단계의 map은 정해진 크기 범위의 물체를 예측한다.
            </p>}/>
            <h3>{t("Locations Without Anchors", "Anchor를 사용하지 않는 방법")}</h3>
            <T en={<p>
                FCOS (Tian et al., 2019) predicts at each position of the feature map the distances <M x="(l, t, r, b)"/> from the corresponding image point to the four sides of the box. No sizes and ratios have to be chosen. The detector of this page follows this design. It has seven convolutional layers and a stride of 4, so a 64×64 image gives 16×16 locations, each with
                four class scores and four distances:
            </p>} ko={<p>
                FCOS(Tian et al., 2019)는 feature map의 각 위치에서 대응하는 이미지의 점으로부터 box의 네 변까지의 거리 <M x="(l, t, r, b)"/>를 예측한다. Anchor의 크기와 비율을 정할 필요가 없다. 이 페이지의 detector도 이 방법을 따른다. Convolutional layer가 일곱 개이고 stride가 4이므로 64×64 이미지에서 16×16개 위치가 나오며, 위치마다 class score 네
                개와 거리 네 개를 계산한다.
            </p>}/>
            <Equation x="\begin{aligned} (l, t, r, b) &= 4 \exp(z_l, z_t, z_r, z_b) \\ \hat b &= (x_c - l,\; y_c - t,\; x_c + r,\; y_c + b), \qquad (x_c, y_c) = 4\, (\mathrm{col} + \tfrac12,\; \mathrm{row} + \tfrac12) \end{aligned}" terms={[
                ["z_l, \\dots, z_b", t("four outputs of the network at the location", "이 위치에서 신경망의 출력 네 개")],
                ["l, t, r, b", t("distances to the left, top, right and bottom sides, in pixels", "왼쪽, 위, 오른쪽, 아래 변까지의 거리(픽셀)")],
                ["(x_c, y_c)", t("center of the location in the image; the stride is 4 pixels", "이미지에서 이 위치의 중심. Stride는 4 픽셀이다")],
                ["\\hat b", t("predicted box", "예측한 box")],
            ]}/>
            <T en={<p>
                In training, a location is positive if it lies inside a true box and within 1.5 strides of its center. If several objects qualify, the smallest one is used. The loss is the focal loss, which is derived below, summed over all locations and classes, plus <M x="-\log \operatorname{IoU}"/> at the positive locations, divided by their number.
            </p>} ko={<p>
                학습할 때는 정답 box 안에 있고 그 중심에서 stride의 1.5배 이내인 위치를 positive로 둔다. 해당하는 물체가 여러 개이면 가장 작은 물체를 사용한다. Loss는 모든 위치와 class에 대한 focal loss(아래에서 설명한다)의 합과 positive 위치에서의 <M x="-\log \operatorname{IoU}"/>의 합을 더하여 positive의 수로 나눈 값이다.
            </p>}/>

            <h2>{t("Two-Stage and One-Stage Detectors", "Two-stage detector와 one-stage detector")}</h2>
            <T en={<ul>
                <li><strong>R-CNN</strong> (Girshick et al., 2014) computes about 2,000 region proposals per image with a separate algorithm, resizes each region and classifies it with a pretrained CNN. Fine-tuning the CNN raised its mAP on VOC 2007 by 8 points to 54.2%.</li>
                <li><strong>Fast R-CNN</strong> (Girshick, 2015) runs the convolutional layers once per image and extracts the features of each region from the shared map by pooling.</li>
                <li><strong>Faster R-CNN</strong> (Ren et al., 2015) also computes the proposals from the shared map, with a small network that classifies anchors as object or background. The second stage classifies about 300 proposals and corrects their boxes.</li>
                <li><strong>YOLO</strong> (Redmon et al., 2016) removes the second stage. It divides the image into 7×7 cells, and each predicts two boxes and one distribution over the classes. It processed 45 images per second, with an mAP of 63.4% on VOC 2007.</li>
                <li><strong>RetinaNet</strong> (Lin et al., 2017b) and <strong>FCOS</strong> are one-stage detectors on a feature pyramid with about 100,000 anchors or fewer locations.</li>
            </ul>} ko={<ul>
                <li><strong>R-CNN</strong>(Girshick et al., 2014)은 별도의 알고리즘으로 이미지마다 약 2,000개의 region proposal을 구하고, 각 영역의 크기를 맞춘 뒤 pretrained CNN으로 분류한다. CNN을 fine-tuning하여 VOC 2007의 mAP가 8%p 높아져 54.2%가 되었다.</li>
                <li><strong>Fast R-CNN</strong>(Girshick, 2015)은 convolutional layer를 이미지마다 한 번만 계산하고, 공유한 map에서 pooling으로 각 영역의 feature를 추출한다.</li>
                <li><strong>Faster R-CNN</strong>(Ren et al., 2015)은 proposal도 공유한 map에서 계산한다. 작은 신경망이 anchor를 물체와 배경으로 분류한다. 두 번째 단계에서는 약 300개의 proposal을 분류하고 box를 보정한다.</li>
                <li><strong>YOLO</strong>(Redmon et al., 2016)는 두 번째 단계를 없앴다. 이미지를 7×7개 칸으로 나누고, 칸마다 box 두 개와 class에 대한 분포 하나를 예측한다. 초당 이미지 45장을 처리하면서 VOC 2007에서 mAP 63.4%를 얻었다.</li>
                <li><strong>RetinaNet</strong>(Lin et al., 2017b)과 <strong>FCOS</strong>는 feature pyramid 위의 one-stage detector이다. RetinaNet은 약 100,000개의 anchor를 사용하고, FCOS가 사용하는 위치의 수는 이보다 적다.</li>
            </ul>}/>
            <T en={<p>
                The first stage of a two-stage detector removes most of the background, and the second stage is trained on sampled proposals with a fixed proportion of positives. A one-stage detector sees all candidates, and nearly all of them are background.
            </p>} ko={<p>
                Two-stage detector에서는 첫 단계가 배경의 대부분을 제거하고, 두 번째 단계는 positive의 비율을 정해 추출한 proposal로 학습한다. One-stage detector는 모든 후보를 사용하며, 후보의 거의 전부가 배경이다.
            </p>}/>

            <h2>{t("Class Imbalance and the Focal Loss", "Class imbalance와 focal loss")}</h2>
            <T en={<p>
                Every candidate and class gives a binary classification with the score <M x="z"/> and the label <M x="y"/>. The cross-entropy of a correctly classified background location is small but not 0, and there are many of them. Suppose 1,000 locations with the probability 0.99 for the correct answer and 5 objects with 0.3. The easy locations
                contribute <M x="1000 \cdot 0.01005 = 10.05"/> and the objects <M x="5 \cdot 1.204 = 6.02"/>. Most of the loss comes from locations that need no improvement. The focal loss (Lin et al., 2017b) multiplies the cross-entropy by a factor that vanishes for confident correct answers:
            </p>} ko={<p>
                각 후보와 class는 score가 <M x="z"/>이고 label이 <M x="y"/>인 이진 분류이다. 올바르게 분류한 배경 위치의 cross-entropy는 작지만 0이 아니며, 이러한 위치가 많다. 정답의 확률이 0.99인 위치가 1,000개이고 0.3인 물체가 5개라 하자. 쉬운 위치의 기여는 <M x="1000 \cdot 0.01005 = 10.05"/>, 물체의 기여는 <M x="5 \cdot 1.204 = 6.02"/>이다. 더
                개선할 필요가 없는 위치가 loss의 대부분을 차지한다. Focal loss(Lin et al., 2017b)는 정답의 확률이 높으면 0에 가까워지는 인자를 cross-entropy에 곱한다.
            </p>}/>
            <Equation x="L = -\alpha_y\, (1 - p_t)^{\gamma} \log p_t, \qquad p_t = \sigma(s z), \quad s = 2y - 1" terms={[
                ["z", t("score of one class at one location", "한 위치에서 한 class의 score")],
                ["y", t("label: 1 if the location belongs to an object of the class, otherwise 0", "label. 이 위치가 해당 class의 물체에 속하면 1, 아니면 0")],
                ["p_t", t("probability assigned to the correct answer", "정답에 부여한 확률")],
                ["\\sigma", t("logistic function", "logistic function")],
                ["s", t("sign of the label, 1 or −1", "label의 부호. 1 또는 −1")],
                ["\\gamma", t("new term: focusing parameter, 0 for the cross-entropy, 2 in RetinaNet", "새로 추가된 항. focusing parameter. 0이면 cross-entropy이고 RetinaNet에서는 2")],
                ["\\alpha_y", t("weight of the label, 0.25 for y = 1 and 0.75 for y = 0 in RetinaNet", "label에 대한 가중치. RetinaNet에서는 y = 1이면 0.25, y = 0이면 0.75")],
            ]}/>
            <Theorem title={t("gradient of the focal loss", "focal loss의 gradient")}>
                <Equation x="\frac{\partial L}{\partial z} = s\, \alpha_y\, (1 - p_t)^{\gamma} \left( \gamma\, p_t \log p_t + p_t - 1 \right)" terms={[
                    ["z", t("score", "score")],
                    ["s, \\alpha_y", t("sign and weight of the label", "label의 부호와 가중치")],
                    ["p_t, \\gamma", t("probability of the correct answer and focusing parameter", "정답의 확률과 focusing parameter")],
                ]}/>
                <T en={<p>
                    With <M x="q = 1 - p_t \to 0"/>, its magnitude is <M x="\alpha_y (1 + \gamma)\, q^{\gamma + 1}"/> to leading order. For the cross-entropy it is <M x="\alpha_y\, q"/>.
                </p>} ko={<p>
                    <M x="q = 1 - p_t \to 0"/>일 때 크기는 최저차에서 <M x="\alpha_y (1 + \gamma)\, q^{\gamma + 1}"/>이다. Cross-entropy에서는 <M x="\alpha_y\, q"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The derivative of the logistic function gives <M x="\partial p_t / \partial z = s\, p_t (1 - p_t)"/>. By the product rule, <M x="\partial L / \partial p_t = \alpha_y \left[ \gamma (1 - p_t)^{\gamma - 1} \log p_t - (1 - p_t)^{\gamma} / p_t \right]"/>. The product of both is{" "}
                    <M x="s\, \alpha_y (1 - p_t)^{\gamma} \left[ \gamma\, p_t \log p_t - (1 - p_t) \right]"/>. For small <M x="q"/>, <M x="p_t \log p_t = -q + O(q^2)"/>, so the bracket is <M x="-(1 + \gamma)\, q"/> to leading order.
                </p>} ko={<p>
                    Logistic function의 미분에서 <M x="\partial p_t / \partial z = s\, p_t (1 - p_t)"/>이다. 곱의 미분법에 의해 <M x="\partial L / \partial p_t = \alpha_y \left[ \gamma (1 - p_t)^{\gamma - 1} \log p_t - (1 - p_t)^{\gamma} / p_t \right]"/>이다. 두 식을 곱하면{" "}
                    <M x="s\, \alpha_y (1 - p_t)^{\gamma} \left[ \gamma\, p_t \log p_t - (1 - p_t) \right]"/>이다. <M x="q"/>가 작으면 <M x="p_t \log p_t = -q + O(q^2)"/>이므로 괄호 안은 최저차에서 <M x="-(1 + \gamma)\, q"/>이다.
                </p>}/>
            </Proof>
            <T en={<>
                <p>
                    For <M x="\gamma = 2"/> and <M x="p_t = 0.9"/>, the loss is 100 times and the gradient 35 times smaller than for the cross-entropy. For <M x="p_t = 0.1"/> the loss is only 1.23 times smaller, and the gradient is larger, 1.10 instead of 0.90. In the example above, the easy locations now contribute 0.03% of the total loss.
                </p>
                <p>
                    There are two consequences. First, if all scores start near 0, the background dominates the first steps for any <M x="\gamma"/>, because every <M x="p_t"/> is 0.5. The bias of the last layer is therefore initialized such that all probabilities start at <M x="\pi = 0.01"/>, <M x="b = \log(\pi / (1 - \pi)) = -4.6"/>. Second, the minimizer of the expected focal
                    loss is not the true probability. If an object is present in 10% of indistinguishable cases, the cross-entropy is minimized by <M x="p = 0.1"/> and the focal loss with <M x="\gamma = 2"/> and equal weights by <M x="p = 0.31"/>. The scores order the detections, which is sufficient for AP, but they are not probabilities.
                </p>
            </>} ko={<>
                <p>
                    <M x="\gamma = 2"/>, <M x="p_t = 0.9"/>이면 cross-entropy에 비해 loss는 100분의 1, gradient는 35분의 1이다. <M x="p_t = 0.1"/>이면 loss는 1.23분의 1로만 줄어들고, gradient는 0.90에서 1.10으로 오히려 커진다. 위의 예에서 쉬운 위치가 전체 loss에서 차지하는 비율은 0.03%가 된다.
                </p>
                <p>
                    여기에서 두 가지 결과가 나온다. 첫째, 모든 score가 0 근처에서 시작하면 모든 <M x="p_t"/>가 0.5이므로 <M x="\gamma"/>와 관계없이 처음 step에서는 배경이 loss를 지배한다. 그래서 모든 확률이 <M x="\pi = 0.01"/>에서 시작하도록 마지막 layer의 bias를 <M x="b = \log(\pi / (1 - \pi)) = -4.6"/>으로 초기화한다. 둘째, focal
                    loss의 기댓값을 최소화하는 값은 실제 확률이 아니다. 구별할 수 없는 경우 중 10%에 물체가 있으면 cross-entropy는 <M x="p = 0.1"/>에서 최소이지만, 가중치가 같고 <M x="\gamma = 2"/>인 focal loss는 <M x="p = 0.31"/>에서 최소이다. Score는 detection의 순서를 정하므로 AP를 계산하는 데는 충분하지만, 확률로 해석할 수는 없다.
                </p>
            </>}/>

            <h2>Non-Maximum Suppression</h2>
            <T en={<p>
                Neighboring locations see the same object and return nearly identical boxes. Non-maximum suppression (NMS) goes through the detections in the order of their scores and keeps a detection unless its IoU with an already kept one of the same class exceeds a threshold <M x="\tau"/>. The result has two properties. Any two kept boxes of a class have an IoU of
                at most <M x="\tau"/>, and every removed box overlaps a kept box with a higher score by more than <M x="\tau"/>. Both follow directly from the rule.
            </p>} ko={<p>
                이웃한 위치는 같은 물체를 보고 거의 같은 box를 출력한다. Non-maximum suppression(NMS)은 score 순서로 detection을 하나씩 검사하여, 이미 유지하기로 한 같은 class의 detection과의 IoU가 threshold <M x="\tau"/>보다 크면 제거하고 그렇지 않으면 유지한다. 결과는 두 가지 성질을 갖는다. 유지한 같은 class의 두 box의 IoU는 <M x="\tau"/> 이하이고, 제거한 모든 box는 score가
                더 높은 어떤 유지된 box와 <M x="\tau"/>보다 많이 겹친다. 두 성질은 규칙에서 바로 나온다.
            </p>}/>
            <T en={<p>
                The first property shows the limit of the method. If two objects of one class have an IoU above <M x="\tau"/>, two exact boxes cannot both be kept. A larger <M x="\tau"/> keeps them but also keeps duplicates whose IoU with the best box is below <M x="\tau"/>. The threshold assumes that duplicates overlap more than different objects do, and in a crowd of
                equal objects this assumption fails. Soft-NMS (Bodla et al., 2017) reduces the scores of overlapping boxes instead of removing them.
            </p>} ko={<p>
                첫째 성질에서 이 방법의 한계를 알 수 있다. 같은 class의 두 물체의 IoU가 <M x="\tau"/>보다 크면, box가 정확하더라도 둘 다 유지할 수 없다. <M x="\tau"/>를 키우면 둘 다 유지되지만, 가장 좋은 box와의 IoU가 <M x="\tau"/>보다 작은 중복 detection도 남는다. 이 threshold는 중복 detection이 서로 다른 물체보다 더 많이 겹친다고 가정하며, 같은 종류의 물체가
                밀집한 장면에서는 이 가정이 성립하지 않는다. Soft-NMS(Bodla et al., 2017)는 겹치는 box를 제거하지 않고 score를 낮춘다.
            </p>}/>

            <h2>{t("Set Prediction and Bipartite Matching", "Set prediction과 bipartite matching")}</h2>
            <T en={<p>
                DETR (Carion et al., 2020) trains the network to return each object once, so that no suppression is needed. The network outputs a fixed number <M x="N = 100"/> of predictions, each a distribution over the classes and an additional class "no object", and a box. The loss first assigns the true objects to different predictions at the
                lowest total cost:
            </p>} ko={<p>
                DETR(Carion et al., 2020)은 각 물체를 한 번만 출력하도록 신경망을 학습하므로 NMS가 필요하지 않다. 신경망은 고정된 수 <M x="N = 100"/>개의 예측을 출력하며, 각 예측은 class와 추가된 class "no object"에 대한 분포와 box로 이루어진다. Loss를 계산할 때는 먼저 정답 물체를 서로 다른 예측에 전체 비용이 가장 작도록 배정한다.
            </p>}/>
            <Equation x="\hat\sigma = \operatorname*{arg\,min}_{\sigma} \sum_{i=1}^{G} c_{i, \sigma(i)}, \qquad c_{ij} = -\hat p_j(k_i) + L_{\mathrm{box}}(b_i, \hat b_j)" terms={[
                ["\\sigma", t("new term: assignment of every true object to a different prediction", "새로 추가된 항. 각 정답 물체를 서로 다른 예측에 배정하는 함수")],
                ["G", t("number of true objects, at most N", "정답 물체의 수. N 이하이다")],
                ["c_{ij}", t("cost of assigning object i to prediction j", "물체 i를 예측 j에 배정하는 비용")],
                ["\\hat p_j(k_i)", t("probability that prediction j gives to the class of object i", "예측 j가 물체 i의 class에 부여한 확률")],
                ["b_i, \\hat b_j", t("true box of object i and box of prediction j", "물체 i의 정답 box와 예측 j의 box")],
                ["L_{\\mathrm{box}}", t("distance between the boxes, a weighted sum of 1 − GIoU and the absolute differences of the coordinates", "두 box 사이의 거리. 1 − GIoU와 좌표 차이의 절댓값의 가중합이다")],
            ]}/>
            <T en={<p>
                The assigned predictions are then trained toward their object, and all others toward "no object". A second prediction of the same object is not assigned and thus receives the loss of a background prediction. This teaches the network to suppress duplicates. It can do so because its predictions are computed together by the self-attention of a
                transformer (<PageLink slug="transformer"/>). The minimum over all assignments does not depend on the order of the predictions or of the objects.
            </p>} ko={<p>
                그다음 배정된 예측은 해당 물체를 향해, 나머지는 모두 "no object"를 향해 학습한다. 같은 물체에 대한 두 번째 예측은 배정되지 않으므로 배경과 같은 loss를 받는다. 이를 통해 신경망은 중복을 억제하도록 학습된다. 이것이 가능한 이유는 모든 예측을 transformer의 self-attention으로 함께 계산하기 때문이다(<PageLink slug="transformer"/>). 모든 배정에
                대한 최솟값은 예측이나 물체의 순서에 의존하지 않는다.
            </p>}/>
            <T en={<p>
                There are <M x="N!/(N-G)!"/> assignments. The Hungarian method (Kuhn, 1955) finds the best one in polynomial time. Its result can be verified by a certificate.
            </p>} ko={<p>
                가능한 배정은 <M x="N!/(N-G)!"/>개이다. Hungarian method(Kuhn, 1955)는 가장 좋은 배정을 다항 시간에 찾는다. 결과가 최적인지는 다음 조건으로 확인할 수 있다.
            </p>}/>
            <Theorem title={t("certificate of optimality", "최적성의 충분조건")}>
                <T en={<p>
                    Let <M x="u_i"/> and <M x="v_j \le 0"/> satisfy <M x="u_i + v_j \le c_{ij}"/> for all pairs. If an assignment <M x="\sigma"/> has <M x="u_i + v_{\sigma(i)} = c_{i,\sigma(i)}"/> for every object <M x="i"/>, and <M x="v_j = 0"/> for every prediction <M x="j"/> without an object, then <M x="\sigma"/> has the lowest total cost.
                </p>} ko={<p>
                    모든 쌍에서 <M x="u_i + v_j \le c_{ij}"/>이고 <M x="v_j \le 0"/>이라 하자. 배정 <M x="\sigma"/>가 모든 물체 <M x="i"/>에서 <M x="u_i + v_{\sigma(i)} = c_{i,\sigma(i)}"/>를 만족하고, 물체가 배정되지 않은 모든 예측 <M x="j"/>에서 <M x="v_j = 0"/>이면, <M x="\sigma"/>의 전체 비용이 가장 작다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Let <M x="\rho"/> be any assignment. Then <M x="\sum_i c_{i,\rho(i)} \ge \sum_i u_i + \sum_i v_{\rho(i)} \ge \sum_i u_i + \sum_j v_j"/>, where the last step adds the remaining <M x="v_j \le 0"/>. For <M x="\sigma"/> both inequalities are equalities, so its cost is the lower bound.
                </p>} ko={<p>
                    임의의 배정 <M x="\rho"/>에 대해 <M x="\sum_i c_{i,\rho(i)} \ge \sum_i u_i + \sum_i v_{\rho(i)} \ge \sum_i u_i + \sum_j v_j"/>이다. 마지막 단계에서는 나머지 <M x="v_j \le 0"/>을 더했다. <M x="\sigma"/>에서는 두 부등식이 모두 등식이므로 비용이 이 하한과 같다.
                </p>}/>
            </Proof>
            <Example title={t("three objects and three predictions", "물체 세 개와 예측 세 개")}>
                <Equation x="c = \begin{pmatrix} 1 & 2 & 8 \\ 2 & 6 & 9 \\ 5 & 7 & 4 \end{pmatrix}, \qquad u = \begin{pmatrix} 2 \\ 3 \\ 4 \end{pmatrix}, \quad v = (-1, 0, 0), \qquad c_{ij} - u_i - v_j = \begin{pmatrix} 0 & 0 & 6 \\ 0 & 3 & 6 \\ 2 & 3 & 0 \end{pmatrix}" terms={[
                    ["c", t("costs, one row per object", "비용. 행이 물체이다")],
                    ["u, v", t("numbers that certify the result", "결과의 최적성을 보이는 값")],
                ]}/>
                <T en={<p>
                    Taking the cheapest pair first assigns object 1 to prediction 1 and leaves <M x="6 + 4"/> for the others, a total of 11. The assignment <M x="(2, 1, 3)"/> costs <M x="2 + 2 + 4 = 8"/>. All reduced costs are nonnegative and 0 on its pairs, and <M x="\sum u_i + \sum v_j = 9 - 1 = 8"/>, so no assignment costs less.
                </p>} ko={<p>
                    가장 작은 비용의 쌍을 먼저 고르면 물체 1이 예측 1에 배정되고 나머지에서 <M x="6 + 4"/>가 들어 전체 비용이 11이다. 배정 <M x="(2, 1, 3)"/>의 비용은 <M x="2 + 2 + 4 = 8"/>이다. 줄인 비용 <M x="c_{ij} - u_i - v_j"/>는 모두 음수가 아니고 이 배정의 쌍에서 0이며, <M x="\sum u_i + \sum v_j = 9 - 1 = 8"/>이므로 비용이 더 작은 배정은
                    없다.
                </p>}/>
            </Example>
            <T en={<p>
                The algorithm adds one object at a time and maintains such numbers <M x="u"/> and <M x="v"/>. The new object starts a shortest-path search over the reduced costs until a free prediction is reached. The assignments along the path are exchanged, and <M x="u"/> and <M x="v"/> are changed by the path lengths, which keeps all conditions of the theorem. The
                cost is <M x="O(G^2 N)"/> operations.
            </p>} ko={<p>
                알고리즘은 이러한 <M x="u"/>와 <M x="v"/>를 유지하면서 물체를 하나씩 추가한다. 새 물체에서 시작하여 줄인 비용에 대한 최단 경로를 비어 있는 예측에 도달할 때까지 탐색한다. 그다음 경로를 따라 배정을 교환하고 경로의 길이만큼 <M x="u"/>와 <M x="v"/>를 바꾸면 정리의 조건이 모두 유지된다. 연산 수는 <M x="O(G^2 N)"/>이다.
            </p>}/>

            <Algorithm code={`def detect(image, score, τ):
    p, distances ← network(image)                  # 1
    D ← [(k, p[k, r, c], box(r, c)) for all k, r, c
         with p[k, r, c] ≥ score]
    kept ← []
    for d in D by decreasing score:                # 2
        if IoU(d, e) ≤ τ for all e in kept of class d.k:
            kept.append(d)                         # 3
    return kept

def average_precision(D, objects, τ):              # 4
    for d in D by decreasing score:
        g ← free object in the image of d with the largest IoU
        if IoU(d, g) ≥ τ: d is true, g is no longer free
    P, R ← precision and recall after every detection
    P ← running maximum of P from the end          # 5
    return Σ (R[n] - R[n-1]) P[n]`} steps={[
                {en: <>One pass through the network evaluates <M x="16 \cdot 16 \cdot 4 = 1024"/> scores.</>, ko: <>신경망을 한 번 계산하여 score <M x="16 \cdot 16 \cdot 4 = 1024"/>개를 얻는다.</>},
                {en: <>The sort needs <M x="O(m \log m)"/> and the comparisons at most <M x="m(m-1)/2"/> IoU computations for <M x="m"/> candidates.</>, ko: <>후보가 <M x="m"/>개이면 정렬에 <M x="O(m \log m)"/>, 비교에 최대 <M x="m(m-1)/2"/>번의 IoU 계산이 필요하다.</>},
                {en: <>Two objects of different classes never suppress each other.</>, ko: <>Class가 다른 두 물체는 서로를 제거하지 않는다.</>},
                {en: <>One class. The detections of all images are sorted together, so the scores must be comparable between images.</>, ko: <>한 class에 대한 계산이다. 모든 이미지의 detection을 함께 정렬하므로 score는 이미지 사이에서 비교할 수 있어야 한다.</>},
                {en: <>COCO evaluates the interpolated precision at 101 fixed values of the recall instead of the exact area.</>, ko: <>COCO는 정확한 넓이 대신 고정된 recall 101개에서 interpolated precision을 평가한다.</>},
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                The detector has 75,560 parameters and was trained on 20,000 rendered scenes with one to five shapes of 11 to 27 pixels, for 3,000 steps with 32 images each. The figure uses scenes that were not in the training set. The display before NMS shows the boxes of the neighboring locations. In a scene where two objects of one class overlap, lowering the NMS
                threshold removes one of them. The one-to-one matching assigns each true object to a different prediction with the cost <M x="-p - \operatorname{IoU}"/>.
            </p>} ko={<p>
                Detector의 파라미터는 75,560개이다. 11~27 픽셀 크기의 도형이 한 개에서 다섯 개 있는 렌더링한 장면 20,000장으로, 한 번에 이미지 32장씩 3,000 step 동안 학습했다. 그림에는 학습에 사용하지 않은 장면이 나온다. NMS 이전의 box를 표시하면 이웃한 위치에서 나온 box가 모두 보인다. 같은 class의 두 물체가 겹친 장면에서 NMS threshold를 낮추면 둘
                중 하나가 제거된다. 일대일 matching은 비용 <M x="-p - \operatorname{IoU}"/>로 각 정답 물체를 서로 다른 예측에 배정한다.
            </p>}/>
            <DetectionLab/>

            <h2>{t("Results", "실험 결과")}</h2>
            <table>
                <caption>{t("Table 1. Detections per image and average precision (%) on 1,000 new scenes with 2,999 objects, for different NMS thresholds. One trained detector, score threshold 0.05", "표 1. NMS threshold에 따른 이미지당 detection의 수와 average precision(%). 물체 2,999개가 있는 새로운 장면 1,000장에서 detector 하나로 측정했고 score threshold는 0.05이다")}</caption>
                <thead><tr><th>NMS threshold</th>{["0.1", "0.3", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"].map((v) => <th key={v}>{v}</th>)}</tr></thead>
                <tbody>
                    <tr><th>{t("detections per image", "이미지당 detection")}</th><td>7.9</td><td>10.3</td><td>15.0</td><td>18.7</td><td>23.6</td><td>30.2</td><td>42.3</td><td>83.4</td></tr>
                    <tr><th>AP</th><td>82.1</td><td>84.3</td><td>85.4</td><td>85.9</td><td>86.1</td><td>85.6</td><td>80.7</td><td>27.4</td></tr>
                    <tr><th>AP₅₀</th><td>93.5</td><td>96.1</td><td>97.2</td><td>97.3</td><td>97.1</td><td>95.9</td><td>89.0</td><td>29.5</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Without suppression (threshold 1.0), every object is returned many times and AP falls to 27.4. A small threshold removes objects. The effect is concentrated in crowded scenes. On the 40 scenes that contain two objects of one class with an IoU above 0.3, AP is 67.2 with the threshold 0.6 and 56.9 with 0.3. Image 4 of the demo shows a further error. A box that covers
                parts of two adjacent squares has the highest score of the three square detections (0.88), although its IoU with the two squares is only 0.52 and 0.46. With the threshold 0.45 it removes the two accurate boxes.
            </p>} ko={<p>
                중복을 제거하지 않으면(threshold 1.0) 각 물체가 여러 번 출력되어 AP가 27.4로 떨어진다. Threshold가 작으면 물체가 제거되며, 이 영향은 밀집한 장면에 집중된다. 같은 class의 두 물체의 IoU가 0.3보다 큰 장면 40장에서 AP는 threshold 0.6에서 67.2, 0.3에서 56.9이다. 데모의 이미지 4에서는 다른 오류도 볼 수 있다. 인접한 두 정사각형에 걸친 box가 정사각형
                detection 세 개 중 score가 가장 높지만(0.88), 두 정사각형과의 IoU는 0.52와 0.46에 그친다. Threshold가 0.45이면 이 box가 정확한 두 box를 제거한다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Average precision (%) on the same scenes with NMS threshold 0.6. The two values belong to two trainings with different initial weights. The last column is the share of the background locations with p < 0.1 in the classification loss of one trained detector (200 scenes)", "표 2. 같은 장면에서 NMS threshold 0.6으로 측정한 average precision(%). 두 값은 초깃값이 다른 두 번의 학습 결과이다. 마지막 열은 학습한 detector 하나의 classification loss에서 p < 0.1인 배경 위치가 차지하는 비율이다(장면 200장)")}</caption>
                <thead><tr><th>{t("classification loss", "classification loss")}</th><th>AP</th><th>AP₅₀</th><th>AP₇₅</th><th>{t("share of easy background", "쉬운 배경의 비율")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("focal loss, γ = 2, α = 0.25", "focal loss, γ = 2, α = 0.25")}</th><td>85.9, 85.4</td><td>97.3, 97.5</td><td>92.0, 91.6</td><td>0.4%</td></tr>
                    <tr><th>{t("cross-entropy, γ = 0", "cross-entropy, γ = 0")}</th><td>80.6, 80.8</td><td>97.0, 96.9</td><td>88.1, 89.0</td><td>43.1%</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Both losses were evaluated on the same trained detector for the last column. There are 37 easy background scores per positive one. With the focal loss, their share of the classification loss is negligible. AP₅₀ is nearly the same for both, so the cross-entropy also finds the objects at this moderate imbalance. The focal loss is better at high IoU. One possible reason is
                that a smaller classification loss gives more weight to the box loss in the sum. This experiment does not separate the two effects. On COCO, with about 100,000 anchors per image, Lin et al. (2017b) report an AP of 31.1 for the cross-entropy with balanced weights and 34.0 for <M x="\gamma = 2"/>.
            </p>} ko={<p>
                마지막 열은 학습한 detector 하나에 두 loss를 모두 적용하여 계산한 값이다. Positive score 하나마다 쉬운 배경 score가 37개 있다. Focal loss에서는 이들이 classification loss에서 차지하는 비율이 무시할 만큼 작다. AP₅₀은 거의 같으므로, 이 정도의 imbalance에서는 cross-entropy로도 물체를 찾는다. 높은 IoU에서는 focal loss가 더 좋다. Classification loss가 작아져
                전체 loss에서 box loss의 비중이 커진 것이 원인일 수 있으나, 이 실험으로는 두 효과를 구분할 수 없다. 이미지마다 anchor가 약 100,000개인 COCO에서 Lin et al.(2017b)이 보고한 AP는 가중치를 조절한 cross-entropy가 31.1, <M x="\gamma = 2"/>인 focal loss가 34.0이다.
            </p>}/>
            <table>
                <caption>{t("Table 3. AP on COCO as reported in the cited papers, not measured on this site. The first three rows refer to the test-dev set, the last two to the validation set", "표 3. 인용한 논문에 보고된 COCO에서의 AP. 이 사이트에서 측정한 값이 아니다. 처음 세 행은 test-dev set, 마지막 두 행은 validation set에 대한 값이다")}</caption>
                <thead><tr><th>detector</th><th>{t("type", "방식")}</th><th>AP</th><th>{t("source", "출처")}</th></tr></thead>
                <tbody>
                    <tr><th>Faster R-CNN, ResNet-101-FPN</th><td>two-stage, NMS</td><td>36.2</td><td>Lin et al. (2017b)</td></tr>
                    <tr><th>RetinaNet, ResNet-101-FPN</th><td>one-stage, NMS</td><td>39.1</td><td>Lin et al. (2017b)</td></tr>
                    <tr><th>FCOS, ResNet-101-FPN</th><td>one-stage, NMS</td><td>41.5</td><td>Tian et al. (2019)</td></tr>
                    <tr><th>{t("Faster R-CNN, ResNet-50-FPN, improved training", "Faster R-CNN, ResNet-50-FPN, 개선된 학습 방법")}</th><td>two-stage, NMS</td><td>42.0</td><td>Carion et al. (2020)</td></tr>
                    <tr><th>DETR, ResNet-50</th><td>set prediction</td><td>42.0</td><td>Carion et al. (2020)</td></tr>
                </tbody>
            </table>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Boxes.</strong> A box describes a long, tilted object poorly. Its box contains mostly background, and boxes of parallel objects overlap strongly. Oriented boxes or masks (<PageLink slug="segmentation"/>) are used in such cases.</li>
                <li><strong>Known classes.</strong> The detector returns only the classes of its training set. An unknown object is either missed or assigned to a wrong class, in some cases with a high score.</li>
                <li><strong>Score threshold.</strong> AP summarizes all thresholds, and an application uses one. The threshold must be chosen from the costs of missed objects and of false detections, on images from the application.</li>
                <li><strong>Small objects and crowds.</strong> Both are limited by the stride and by NMS. The original DETR was weaker than Faster R-CNN on small objects (20.5 against 26.6 AP) and was trained for 500 epochs.</li>
                <li><strong>Position in space.</strong> A box is a region of the image. Computing the position of the object in the coordinate frame of a robot requires depth and the camera parameters.</li>
            </ul>} ko={<ul>
                <li><strong>Box의 표현력.</strong> 길고 기울어진 물체는 box로 잘 나타낼 수 없다. Box의 대부분이 배경이고, 나란한 물체들의 box는 서로 많이 겹친다. 이러한 경우에는 회전한 box나 mask를 사용한다(<PageLink slug="segmentation"/>).</li>
                <li><strong>정해진 class.</strong> Detector는 학습 데이터에 있는 class만 출력한다. 처음 보는 물체는 검출하지 못하거나 다른 class로 분류하며, 이때 score가 높은 경우도 있다.</li>
                <li><strong>Score threshold.</strong> AP는 모든 threshold를 종합한 값이지만 실제로는 threshold 하나를 사용한다. 실제 환경의 이미지에서, 물체를 놓치는 비용과 잘못 검출하는 비용을 고려하여 정해야 한다.</li>
                <li><strong>작은 물체와 밀집한 장면.</strong> 각각 stride와 NMS에 의해 제한된다. 처음 발표된 DETR은 작은 물체에서 Faster R-CNN보다 성능이 낮았고(AP 20.5와 26.6), 500 epoch 동안 학습해야 했다.</li>
                <li><strong>공간에서의 위치.</strong> Box는 이미지의 영역이다. 로봇 좌표계에서 물체의 위치를 구하려면 depth와 카메라 파라미터가 필요하다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/vision/detection.py", code: python}, {path: "document/src/engine/detection.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>H. W. Kuhn, <a href="https://doi.org/10.1002/nav.3800020109">The Hungarian method for the assignment problem</a>, Naval Research Logistics Quarterly, 1955.</li>
                <li>M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman, <a href="https://doi.org/10.1007/s11263-009-0275-4">The Pascal Visual Object Classes (VOC) Challenge</a>, International Journal of Computer Vision, 2010.</li>
                <li>R. Girshick, J. Donahue, T. Darrell, J. Malik, <a href="https://arxiv.org/abs/1311.2524">Rich feature hierarchies for accurate object detection and semantic segmentation</a>, 2014.</li>
                <li>T.-Y. Lin et al., <a href="https://arxiv.org/abs/1405.0312">Microsoft COCO: Common Objects in Context</a>, 2014.</li>
                <li>R. Girshick, <a href="https://arxiv.org/abs/1504.08083">Fast R-CNN</a>, 2015.</li>
                <li>S. Ren, K. He, R. Girshick, J. Sun, <a href="https://arxiv.org/abs/1506.01497">Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks</a>, 2015.</li>
                <li>J. Redmon, S. Divvala, R. Girshick, A. Farhadi, <a href="https://arxiv.org/abs/1506.02640">You Only Look Once: Unified, Real-Time Object Detection</a>, 2016.</li>
                <li>J. Yu, Y. Jiang, Z. Wang, Z. Cao, T. Huang, <a href="https://arxiv.org/abs/1608.01471">UnitBox: An Advanced Object Detection Network</a>, 2016.</li>
                <li>T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, S. Belongie, <a href="https://arxiv.org/abs/1612.03144">Feature Pyramid Networks for Object Detection</a>, 2017a.</li>
                <li>T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár, <a href="https://arxiv.org/abs/1708.02002">Focal Loss for Dense Object Detection</a>, 2017b.</li>
                <li>N. Bodla, B. Singh, R. Chellappa, L. S. Davis, <a href="https://arxiv.org/abs/1704.04503">Soft-NMS: Improving Object Detection With One Line of Code</a>, 2017.</li>
                <li>H. Rezatofighi, N. Tsoi, J. Gwak, A. Sadeghian, I. Reid, S. Savarese, <a href="https://arxiv.org/abs/1902.09630">Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression</a>, 2019.</li>
                <li>Z. Tian, C. Shen, H. Chen, T. He, <a href="https://arxiv.org/abs/1904.01355">FCOS: Fully Convolutional One-Stage Object Detection</a>, 2019.</li>
                <li>N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, S. Zagoruyko, <a href="https://arxiv.org/abs/2005.12872">End-to-End Object Detection with Transformers</a>, 2020.</li>
            </ul>
        </>
    )
}

export default ObjectDetection
