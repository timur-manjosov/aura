"use client";

import Link from "next/link";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { HeaderMenu } from "@/components/site/HeaderMenu";
import { Icon } from "@/components/ui/Icon";
import { guildInitial } from "@/lib/api";

export function AccountMenu({ name, onSignOut }: { name: string; onSignOut: () => void }) {
  const { translate } = useTranslation();
  return (
    <HeaderMenu
      kind="account"
      label={translate("signed_in_as", { name })}
      trigger={<><b>{guildInitial(name)}</b><bdi>{name}</bdi><Icon name="down" size={14} /></>}
    >
      <Link href="/"><Icon name="grid" />{translate("dashboard_heading")}</Link>
      <Link href="/setup"><Icon name="server" />{translate("my_servers")}</Link>
      <button type="button" data-sign-out onClick={onSignOut}><Icon name="exit" />{translate("logout_button")}</button>
    </HeaderMenu>
  );
}
