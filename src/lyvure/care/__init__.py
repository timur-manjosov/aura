"""Knowledge care (Stufe 6h): finding facts a moderator should look at again.

A server's knowledge goes stale in four recognisable ways: a fact names a date
that has passed, a newer fact replaces an older one nobody retired, two facts
say the same thing, and two facts give different values for one detail. This
package finds those cases and proposes them to the moderators; it never
changes a fact on its own.

Every module here except `lyvure.care.scan` is pure (no database, no Discord, no
model call). Nothing here is part of the knowledge model: a suggestion is a
derivation of the facts' own text and can be recomputed at any time.
"""
