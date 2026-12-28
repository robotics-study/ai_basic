import {Kind} from "../engine/planar"
import {useTr} from "../i18n"

// 평면 위의 grasp 위치 분포를 고르는 버튼. diffusion과 flow matching의 그림이 같은 분포를 쓴다.
const KindChips = ({kind, onKind}: {kind: Kind; onKind: (kind: Kind) => void}) => {
    const t = useTr()
    const names: Array<[Kind, string]> = [
        ["rim", t("rim of a bowl", "그릇의 테두리")], ["sides", t("two handles", "두 손잡이")], ["objects", t("three objects", "물체 세 개")]]
    return (
        <div className="row">
            {names.map(([k, name]) => <button key={k} className={k === kind ? "chip on" : "chip"} onClick={() => onKind(k)}>{name}</button>)}
        </div>
    )
}

export default KindChips
