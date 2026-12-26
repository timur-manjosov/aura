"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { LinkButton } from "@/components/ui/Button";
import { Container } from "@/components/ui/Container";
import { Icon } from "@/components/ui/Icon";
import { LOGIN_PATH, SECTION_IDS } from "@/lib/site";

import { AskDemo } from "./AskDemo";
import { useDemo } from "./useDemo";
import styles from "./Hero.module.css";

export function Hero() {
  const { translate } = useTranslation();
  const demo = useDemo();
  return (
    <Container>
      <div className={styles.intro}>
        <h1>{translate("hero_title")}<br />{translate("hero_title_second")}</h1>
        <p>{translate("hero_body")}</p>
        <div className={styles.actions}>
          <LinkButton href={LOGIN_PATH} plain>
            <Icon name="discord" size={21} />{translate("login_button")}<Icon name="right" size={17} />
          </LinkButton>
          <a href={`#${SECTION_IDS.how}`} onClick={() => demo.seek(demo.reduced ? 3 : 0, !demo.reduced)}>
            <Icon name="play" size={16} />{translate("hero_cta_secondary")}
          </a>
        </div>
      </div>
      <AskDemo demo={demo} />
    </Container>
  );
}
