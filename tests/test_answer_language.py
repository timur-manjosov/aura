"""Locale selection for unambiguous multilingual member questions."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize(
    ("question", "locale"),
    [
        ("Where is the dance class?", "en-US"),
        ("¿A qué hora empieza la visita?", "es-ES"),
        ("Quando começa a visita?", "pt-BR"),
        ("In welchem Raum ist der Kurs?", "de"),
        ("Où se réunit le club ?", "fr"),
        ("Toplantı ne zaman?", "tr"),
        ("Kiedy jest zebranie?", "pl"),
        ("金曜の練習は何時から？", "ja"),
        ("합창연습언제예요?", "ko"),
        ("When is 合唱練習?", "en-US"),
        ("Wann ist der Game Night Workshop?", "de"),
        ("ゲームの時間は？ Please respond in English.", "ja"),
    ],
)
def test_clear_language_takes_priority_over_guild(question: str, locale: str) -> None:
    from lyvure.language import question_locale

    assert question_locale(question, "ko" if locale != "ko" else "en-US") == locale


@pytest.mark.parametrize("short", ["Minecraft?", "B17", "Café", "", "🚂", "#events", "✨" * 10_000])
def test_no_guess_on_keywords(short: str) -> None:
    from lyvure.language import question_locale

    assert question_locale(short, "pl") == "pl"
    assert question_locale(short, "xx-YY") == "en-US"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("May guests join?", "en-US"),
        ("Is the library still open?", "en-US"),
        ("a que hora cierra", "es-ES"),
        ("Podem entrar crianças sem os pais?", "pt-BR"),
        ("q horas começa", "pt-BR"),
        ("Dürfen Gäste kommen?", "de"),
        ("Ist das Museum offen?", "de"),
        ("Les enfants peuvent-ils venir ?", "fr"),
        ("La bibliothèque est-elle ouverte ?", "fr"),
        ("Kaçta açılır?", "tr"),
        ("KURS KACTA", "tr"),
        ("Kart gerekiyor mu?", "tr"),
        ("Buluşma saati ne?", "tr"),
        ("O ktorej otwieramy?", "pl"),
        ("Ile jest miejsc?", "pl"),
        ("Jaki jest adres?", "pl"),
        ("W jakich salach mamy zajęcia?", "pl"),
    ],
)
def test_inflected_and_informal_questions_override_guild(question: str, expected: str) -> None:
    from lyvure.language import question_locale

    assert question_locale(question, "ja") == expected


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("La piscine ouvre uniquement le matin.", "The pool only opens in the morning."),
        ("La terraza abre solo si no llueve.", "The terrace opens only in dry weather."),
        (
            "Children can only attend with an adult.",
            "Kinder dürfen nur mit einem Erwachsenen kommen.",
        ),
        ("Die Bibliothek ist nur für Mitglieder.", "A biblioteca é somente para os membros."),
    ],
)
def test_distinct_grammatical_markers_indicate_translation(source: str, candidate: str) -> None:
    from lyvure.language import translated_prose

    assert translated_prose(source, candidate)
    assert translated_prose(candidate, source)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("The pool is open", "Guests can swim with an adult."),
        ("Workshop in #general", "Die Kurse finden in #general statt."),
        ("Le club est ouvert.", "Le club « The One and Only » est ouvert."),
        ("Las reuniones son en #the-club.", "El grupo se reúne en #the-club."),
        ("3x XP on Friday", "XP ×3"),
        ("Fête et party in the garden", "Café de la Paix"),
        ("Kursu The New Club sunar.", "Kurs The New Club tarafından sunulur."),
    ],
)
def test_names_and_ambiguous_evidence_are_left_to_the_checker(source: str, candidate: str) -> None:
    from lyvure.language import translated_prose

    assert not translated_prose(source, candidate)


@pytest.mark.parametrize(
    ("source", "translation"),
    [
        ("A sala só abre com reserva.", "The room opens only with a reservation."),
        ("É necessário trazer documentos ao clube.", "You must bring the documents to the club."),
        ("Na área do palco, é preciso cuidado.", "You must be careful in the stage area."),
        ("Não é permitido correr.", "Running is forbidden in the hall."),
        ("Çalışma yalnızca salı günleri yapılır.", "The practice is held on Tuesdays only."),
        ("İşaretli alanda geçişe izin verilmez.", "Access to the marked area is forbidden."),
        ("Nie wolno używać sprzętu klubowego.", "The club equipment must never be used."),
    ],
)
def test_language_cross_check_also_works_for_short_rules(source: str, translation: str) -> None:
    from lyvure.language import translated_prose

    assert translated_prose(source, translation)
    assert translated_prose(translation, source)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("The venue is in Łódź.", "The venue is in Łódź near the station."),
        ("O evento é hoje em #the-lobby.", "É hoje no canal #the-lobby."),
        ("Meeting in İzmir with the team.", "The team meets in İzmir."),
        ("An event on example.com is optional.", "The event is optional."),
        (
            "Społeczność zaprasza na The Main Event.",
            "The Main Event to wydarzenie dla społeczności.",
        ),
    ],
)
def test_foreign_names_do_not_change_short_rule_language(source: str, candidate: str) -> None:
    from lyvure.language import translated_prose

    assert not translated_prose(source, candidate)


@pytest.mark.parametrize(
    ("locale", "message"),
    [
        ("en-US", "Can guests come?"),
        ("en-US", "Do we need a pass?"),
        ("es-ES", "Quién puede venir?"),
        ("es-ES", "Pueden entrar niños?"),
        ("pt-BR", "Quem pode entrar?"),
        ("pt-BR", "É necessário levar documento?"),
        ("de", "Muss ich mich anmelden?"),
        ("de", "Kann man mitmachen?"),
        ("fr", "Peut-on y participer ?"),
        ("fr", "Dois-je apporter un billet ?"),
        ("tr", "KİM KATILABİLİR?"),
        ("tr", "NASIL KAYIT OLURUZ?"),
        ("tr", "Derslere nasil kaydolurum?"),
        ("tr", "Toplantıya kim katılır?"),
        ("tr", "Kim geliyor?"),
        ("tr", "Kim başvuru yapabilir?"),
        ("pl", "Kto może przyjść?"),
        ("pl", "Co trzeba przyniesc?"),
        ("ja", "<#12345678>の集合は何時？"),
        ("ja", "<@!12345678>この部屋は何時に開く？"),
        ("ko", "<@12345678>금요일몇시야?"),
        ("ko", "<@&12345678>오늘몇시에만나요？"),
    ],
)
def test_an_invitation_question_survives_a_different_server_locale(
    locale: str, message: str
) -> None:
    """Question form, case and adjacent Discord tags should not change the answer language."""
    from lyvure.i18n import SUPPORTED_LOCALES
    from lyvure.language import question_locale

    assert {question_locale(message, default) for default in SUPPORTED_LOCALES} == {locale}


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Kim?", "pl"),
        ("Kim Possible?", "pl"),
        ("Can nerede?", "tr"),
        ("Can bugün nerede?", "tr"),
        ("Can Yılmaz?", "pl"),
        ("Can", "pl"),
        ("@kim", "pl"),
        ("<#12345678>", "pl"),
        ("#お知らせ", "pl"),
        ("<@!12345678> #문의", "pl"),
        ("Wann kommt Kim?", "de"),
        ("Where is Kim?", "en-US"),
        ("Can Kim bring guests?", "en-US"),
        ("Kim peut-elle participer ?", "fr"),
        ("Do kiedy można się zapisać?", "pl"),
    ],
)
def test_personal_names_are_not_a_stronger_signal_than_the_question(
    question: str, expected: str
) -> None:
    from lyvure.language import question_locale

    assert question_locale(question, "pl") == expected
