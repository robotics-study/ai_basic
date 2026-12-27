// 한 단위가 여러 입력을 모으는 모양. 색은 자매 사이트와 같은 indigo, cyan 그라디언트다.
const Logo = ({size = 26, id}: {size?: number; id: string}) => (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <defs>
            <linearGradient id={id} x1="0" y1="24" x2="24" y2="0" gradientUnits="userSpaceOnUse">
                <stop stopColor="#6366f1"/><stop offset="1" stopColor="#06b6d4"/>
            </linearGradient>
        </defs>
        <path d="M4.5 5 12 12 4.5 19M4.5 12H19.5M12 12l7.5-7M12 12l7.5 7" stroke={`url(#${id})`} strokeWidth="1.6" strokeLinecap="round"/>
        <g fill={`url(#${id})`}>
            {[[4.5, 5], [4.5, 12], [4.5, 19], [19.5, 5], [19.5, 12], [19.5, 19]].map(([x, y]) => <circle key={`${x} ${y}`} cx={x} cy={y} r="2"/>)}
            <circle cx="12" cy="12" r="3"/>
        </g>
    </svg>
)

export default Logo
