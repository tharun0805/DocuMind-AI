import hashlib
import os
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch

from app import workspace_identity
from streamlit.testing.v1 import AppTest
from utils.validator import MAX_DOCUMENT_BYTES, validate_file


class PublicIdentityTests(unittest.TestCase):
    def test_stable_provider_subject_is_account_key(self):
        alice = {"iss": "https://accounts.google.com", "sub": "google-alice", "email": "old@example.com"}
        updated_email = {**alice, "email": "new@example.com"}
        bob = {**alice, "sub": "google-bob"}
        self.assertEqual(workspace_identity.account_id_from_claims(alice),
                         workspace_identity.account_id_from_claims(updated_email))
        self.assertNotEqual(workspace_identity.account_id_from_claims(alice),
                            workspace_identity.account_id_from_claims(bob))
        self.assertEqual(workspace_identity.account_id_from_claims(alice),
                         workspace_identity.account_id_from_claims({**alice, "iss": "accounts.google.com"}))

    def test_missing_or_invalid_identity_fails_closed(self):
        self.assertIsNone(workspace_identity.account_id_from_claims({"iss": "https://accounts.google.com"}))
        self.assertIsNone(workspace_identity.account_id_from_claims({"iss": "http://example.com", "sub": "alice"}))
        self.assertIsNone(workspace_identity.account_id_from_claims({"iss": "https://example.com", "sub": ""}))
        with patch.dict(os.environ, {"DOCUMIND_PUBLIC_GENERAL_CHAT": "false"}):
            self.assertIsNone(workspace_identity.current_account_id())

    def test_expired_token_and_unencrypted_database_are_rejected(self):
        class User(dict):
            is_logged_in = True

        user = User(iss="https://accounts.google.com", sub="alice", exp=time.time() - 1)
        with patch.dict(os.environ, {"DOCUMIND_PUBLIC_GENERAL_CHAT": "true",
                                          "DOCUMIND_DATABASE_URL": "postgresql://user:pass@host/db?sslmode=disable"}), \
             patch.object(workspace_identity.st, "user", user):
            self.assertIsNone(workspace_identity.current_account_id())
            self.assertIsNone(workspace_identity.database_url())
            user["exp"] = time.time() + 3600
            self.assertIsNotNone(workspace_identity.current_account_id())

    def test_public_chat_stays_closed_without_auth_configuration(self):
        def run_app():
            from app.main import main
            main()

        with patch.dict(os.environ, {"DOCUMIND_PUBLIC_GENERAL_CHAT": "true",
                                          "DOCUMIND_ENABLE_GENERAL_WORKSPACE": "false"}), \
             patch("app.workspace_identity.auth_configured", return_value=False):
            app = AppTest.from_function(run_app, default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(any(widget.key == "general_chat_input" for widget in app.chat_input))

    def test_public_document_mode_uses_the_same_sign_in_gate(self):
        def run_app():
            from app.main import main
            main()

        with patch.dict(os.environ, {"DOCUMIND_PUBLIC_WORKSPACE": "true",
                                          "DOCUMIND_ENABLE_GENERAL_WORKSPACE": "false"}), \
             patch("app.workspace_identity.auth_configured", return_value=False):
            app = AppTest.from_function(run_app, default_timeout=30)
            app.session_state["workspace"] = "document"
            app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.file_uploader), 0)
        self.assertEqual(len(app.chat_input), 0)

    def test_document_upload_limit_is_enforced_server_side(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf") as upload:
            upload.truncate(MAX_DOCUMENT_BYTES + 1)
            self.assertFalse(validate_file(upload.name)[0])

    def test_switching_accounts_clears_document_and_general_session_data(self):
        state = {"_workspace_account_id": "old", "doc_text": "private document",
                 "general_session_chat": [{"content": "private chat"}], "skill_session_catalog": {"x": "private"}}
        with patch.dict(os.environ, {"DOCUMIND_PUBLIC_GENERAL_CHAT": "true"}), \
             patch.object(workspace_identity.st, "session_state", state), \
             patch.object(workspace_identity, "current_account_id", return_value="new"):
            workspace_identity.sync_account_session()
        self.assertEqual(state, {"_workspace_account_id": "new"})


@unittest.skipUnless(os.getenv("DOCUMIND_TEST_DATABASE_URL"), "PostgreSQL test database not configured")
class PostgresIsolationTests(unittest.TestCase):
    def test_two_accounts_cannot_read_or_delete_each_others_data(self):
        from app.workspace_postgres import UserWorkspace

        dsn = os.environ["DOCUMIND_TEST_DATABASE_URL"]
        alice = UserWorkspace(hashlib.sha256(f"alice-{uuid.uuid4().hex}".encode()).hexdigest(), dsn)
        bob = UserWorkspace(hashlib.sha256(f"bob-{uuid.uuid4().hex}".encode()).hexdigest(), dsn)
        alice_chat = alice.create_conversation()
        bob_chat = bob.create_conversation()
        alice.add_message(alice_chat, "user", "Alice private chat")
        bob.add_message(bob_chat, "user", "Bob private chat")
        alice_source = alice.add_source("alice.txt", "Alice private source")
        bob_source = bob.add_source("bob.txt", "Bob private source")
        alice_note = alice.add_note("Alice private note")
        bob_note = bob.add_note("Bob private note")
        alice.save_skill_file("alice-skill", "Alice private skill")
        bob.save_skill_file("bob-skill", "Bob private skill")
        self.assertEqual(alice.reserve_chat_request(daily_limit=1), 1)
        with self.assertRaisesRegex(ValueError, "Daily chat limit"):
            alice.reserve_chat_request(daily_limit=1)
        self.assertEqual(bob.reserve_chat_request(daily_limit=1), 1)

        self.assertEqual([row["id"] for row in alice.list_conversations()], [alice_chat])
        self.assertEqual([row["id"] for row in bob.list_conversations()], [bob_chat])
        self.assertEqual(alice.get_messages(bob_chat), [])
        self.assertEqual(bob.get_messages(alice_chat), [])
        self.assertEqual(alice.list_conversations("Bob private"), [])
        self.assertEqual(bob.list_conversations("Alice private"), [])
        self.assertEqual([row["id"] for row in alice.list_items("sources")], [alice_source])
        self.assertEqual([row["id"] for row in bob.list_items("sources")], [bob_source])
        self.assertEqual([row["id"] for row in alice.list_items("notes")], [alice_note])
        self.assertEqual([row["id"] for row in bob.list_items("notes")], [bob_note])
        self.assertEqual([row["id"] for row in alice.list_skill_files()], ["alice-skill"])
        self.assertEqual([row["id"] for row in bob.list_skill_files()], ["bob-skill"])

        alice.delete_conversation(bob_chat)
        alice.delete_item("sources", bob_source)
        alice.delete_item("notes", bob_note)
        alice.delete_skill_file("bob-skill")
        self.assertEqual(len(bob.get_messages(bob_chat)), 1)
        self.assertEqual(len(bob.list_items("sources")), 1)
        self.assertEqual(len(bob.list_items("notes")), 1)
        self.assertEqual(len(bob.list_skill_files()), 1)
        self.assertEqual(alice.clear_conversations(), 1)
        self.assertEqual(len(bob.list_conversations()), 1)
        alice.delete_all_data()
        self.assertEqual(alice.list_items("sources"), [])
        self.assertEqual(alice.list_items("notes"), [])
        self.assertEqual(alice.list_skill_files(), [])
        self.assertEqual(len(bob.list_conversations()), 1)


if __name__ == "__main__":
    unittest.main()
