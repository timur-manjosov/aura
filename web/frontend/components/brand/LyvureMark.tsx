import styles from "./LyvureMark.module.css";

/** Inline copies of the four masters. The enclosing link supplies the single accessible name. */
export function LyvureMark() {
  return (
    <span className={styles.signature}>
      <span className={styles.light}>
        <svg aria-hidden="true" width="40" height="40" viewBox="0 0 64 64">
          <path fill="#080F10" fillRule="evenodd" d="M8 15H19.5L32 34.5L33 32.94L47.183 27.065L37 41V55H27V41Z"/>
          <path fill="#193434" d="M37.25 26.31L44.5 15H56L52.286 20.082Z"/>
        </svg>
        <svg aria-hidden="true" width="120" height="24" viewBox="0 0 816 163">
          <path fill="#080F10" fillRule="evenodd" d="M0 0H31.5V132H108V160H0Z M92 0H127L161.5 69H165.5L200 0H235L179.25 104.5V160H147.75V104.5Z M248 0H281.5L315 133H319L352.5 0H386L343 160H291Z M404 0H436V100C436 123.5 448 135 469 135C490 135 502 123.5 502 100V0H534V101C534 140.5 509 163 469 163C429 163 404 140.5 404 101Z M560 0H629C663 0 684.5 17 684.5 46.5C684.5 65 674.5 77.5 660 83V86C674.5 88.5 680 97 680 111V160H648.5V118C648.5 105.5 642.5 100 629.5 100H591.5V160H560Z M591.5 27V73H625.5C643.5 73 653 65 653 49.5C653 34.5 643.5 27 625.5 27Z M708 0H815V27.5H739.5V66.25H808V93.25H739.5V132.5H816V160H708Z"/>
        </svg>
      </span>
      <span className={styles.dark}>
        <svg aria-hidden="true" width="40" height="40" viewBox="0 0 64 64">
          <path fill="#F1F7F5" fillRule="evenodd" d="M8 15H19.5L32 34.5L33 32.94L47.183 27.065L37 41V55H27V41Z"/>
          <path fill="#51EFBA" d="M37.25 26.31L44.5 15H56L52.286 20.082Z"/>
        </svg>
        <svg aria-hidden="true" width="120" height="24" viewBox="0 0 816 163">
          <path fill="#F1F7F5" fillRule="evenodd" d="M0 0H31.5V132H108V160H0Z M92 0H127L161.5 69H165.5L200 0H235L179.25 104.5V160H147.75V104.5Z M248 0H281.5L315 133H319L352.5 0H386L343 160H291Z M404 0H436V100C436 123.5 448 135 469 135C490 135 502 123.5 502 100V0H534V101C534 140.5 509 163 469 163C429 163 404 140.5 404 101Z M560 0H629C663 0 684.5 17 684.5 46.5C684.5 65 674.5 77.5 660 83V86C674.5 88.5 680 97 680 111V160H648.5V118C648.5 105.5 642.5 100 629.5 100H591.5V160H560Z M591.5 27V73H625.5C643.5 73 653 65 653 49.5C653 34.5 643.5 27 625.5 27Z M708 0H815V27.5H739.5V66.25H808V93.25H739.5V132.5H816V160H708Z"/>
        </svg>
      </span>
    </span>
  );
}
