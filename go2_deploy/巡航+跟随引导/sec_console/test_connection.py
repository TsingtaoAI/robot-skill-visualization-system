import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from sec_console import connection
from sec_console.storage import ApiError


class ConnectionTests(unittest.TestCase):
    def test_address_is_data_not_command(self):
        self.assertEqual(connection.address('10.0.0.41'),'10.0.0.41')
        for value in ['127.0.0.1','8.8.8.8','1; reboot','10.0.0.1/24',None]:
            with self.assertRaises(ApiError):connection.address(value)

    def test_active_sessions_block_address_change(self):
        for status in [dict(navigation=dict(motion_enabled=True)),
                       dict(navigation=dict(current=dict(active=True))),
                       dict(current=dict(phase='mapping')),
                       dict(operation=dict(state='running'))]:
            with self.assertRaises(ApiError):connection.assert_idle(status)
        connection.assert_idle(dict(navigation=dict(motion_enabled=False,current=dict(active=False))))

    def test_failed_identity_probe_never_stops_services(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(connection,'JOB',Path(tmp)/'job.json'), \
             patch.object(connection,'probe',side_effect=RuntimeError('identity check failed')), \
             patch.object(connection.subprocess,'run') as commands:
            connection.job('apply','10.0.0.42')
            commands.assert_not_called()
            self.assertEqual(connection.read_job()['state'],'failed')

    def test_same_address_probe_does_not_restart(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(connection,'JOB',Path(tmp)/'job.json'), \
             patch.object(connection,'probe',return_value=dict(hotspot_first=True)), \
             patch.object(connection,'configured_ip',return_value='10.0.0.41'), \
             patch.object(connection.subprocess,'run') as commands:
            connection.job('apply','10.0.0.41')
            commands.assert_not_called()
            self.assertEqual(connection.read_job()['state'],'succeeded')

if __name__=='__main__':unittest.main()
