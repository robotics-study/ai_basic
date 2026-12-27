import {useTr} from "../i18n"

const Highlights = () => {
    const t = useTr()
    const cards = [
        {
            kicker: t("demo", "데모"), title: t("Trained models run in the browser", "학습된 모델을 브라우저에서 실행"),
            text: t("Every value in a figure is computed on the page from trained weights. New input leads to a new computation.",
                "그림의 값은 모두 학습된 weight로 페이지에서 계산한다. 입력을 바꾸면 다시 계산한다."),
        },
        {
            kicker: t("figure", "그림"), title: t("Layers drawn in 3D", "3D로 나타낸 layer"),
            text: t("The layers are arranged in the direction of the computation. The view can be rotated, panned and zoomed, and a selected unit shows its connections and its formula.",
                "Layer를 계산 방향대로 배치했다. 화면은 회전, 이동, 확대할 수 있고, unit을 선택하면 연결과 계산식이 표시된다."),
        },
        {
            kicker: t("equations", "수식"), title: t("Symbols defined under each equation", "수식 바로 아래에 기호 설명"),
            text: t("A list under every equation gives the meaning of its symbols and marks the terms that the model introduces.",
                "수식마다 기호의 뜻을 바로 아래에 적고, 그 모델에서 새로 추가된 항을 표시한다."),
        },
        {
            kicker: t("source", "소스"), title: t("Inference in Python and TypeScript", "Python과 TypeScript로 구현한 inference"),
            text: t("Inference is implemented with numpy and in TypeScript without a machine learning framework. A script checks that both versions produce the same numbers.",
                "Inference를 numpy와 TypeScript로 machine learning framework 없이 구현했다. 두 구현이 같은 값을 내는지 스크립트로 확인한다."),
        },
    ]
    return (
        <div className="highlights">
            {cards.map(({kicker, title, text}) => <div key={title}><small>{kicker}</small><b>{title}</b><p>{text}</p></div>)}
        </div>
    )
}

export default Highlights
