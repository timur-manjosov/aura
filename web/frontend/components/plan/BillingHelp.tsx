import { useTranslation } from "@/components/i18n/LocaleProvider";

/** A payer can lose their last server role. This path needs no guild or Stripe access. */
export function BillingHelp() {
  const { translate } = useTranslation();
  return (
    <p>
      {translate("plan_billing_help")} <a href="mailto:support@lyvure.app">support@lyvure.app</a>
    </p>
  );
}
