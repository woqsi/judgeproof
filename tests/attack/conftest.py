# MIT License. Copyright (c) 2026 Woq. See LICENSE.
from .runner import collected, write_table


def pytest_terminal_summary(terminalreporter):
    if collected():
        terminalreporter.section("attack suite: change x request -> expected / got")
        terminalreporter.write_line(write_table())
