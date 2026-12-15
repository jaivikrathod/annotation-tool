"""Service layer shared by the REST API and the CLI.

No ML or persistence logic lives in the API routers or the CLI: both call into
these services, so there is exactly one implementation of each behaviour.
"""
