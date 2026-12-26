"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { Button, LinkButton } from "@/components/ui/Button";
import { Notice } from "@/components/ui/Notice";
import { CALM_CODES, knowledgeErrorKey } from "@/lib/knowledgeErrors";
import { inviteUrl } from "@/lib/site";

type KnowledgeErrorProps = {
  code: string;
  /** Read again; offered only where reading again can help. */
  onRetry: () => void;
  /** Announce the notice: only when it answers something the reader just did. */
  live?: boolean;
};

/**
 * A refused or failed read, in words.
 *
 * A switched-off area, a server Lyvure is not in and a server the reader may
 * not manage are calm states of the page, not failures: they are shown as
 * information and offer no retry, because none would help.
 */
export function KnowledgeError({ code, onRetry, live = false }: KnowledgeErrorProps) {
  const { translate } = useTranslation();
  const calm = CALM_CODES.has(code);
  const invite = inviteUrl();
  return (
    <Notice tone={calm ? "info" : "danger"} live={live}>
      <span>{translate(knowledgeErrorKey(code))}</span>
      {code === "lyvure_not_in_guild" && invite !== null ? (
        <LinkButton size="small" variant="secondary" href={invite} external>
          {translate("setup_invite_button")}
        </LinkButton>
      ) : calm ? null : (
        <Button size="small" onClick={onRetry}>
          {translate("retry_button")}
        </Button>
      )}
    </Notice>
  );
}
