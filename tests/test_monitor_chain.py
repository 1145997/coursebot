import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from coursebot.config import Settings
from coursebot.monitor_chain import (
    RepairChain,
    chain_state_path,
    load_repair_chain,
    save_repair_chain,
)


ATTEMPT = 'a' * 32
RECEIPT = f'C:/repairs/{"b" * 64}.json'


class RepairChainTests(unittest.TestCase):
    def test_watchable_repair_advances_chain_and_ignores_active_duplicate(self):
        chain = RepairChain()
        chain.capture_failure('运行出错：boom', 'dsh')
        self.assertEqual(chain.stages['failure'].status, 'done')

        changed = chain.apply_repair(
            state='dsh_started', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='运行出错：boom')

        self.assertTrue(changed)
        self.assertEqual(chain.stages['delivery'].status, 'done')
        self.assertIn('DSH 排障任务已启动', chain.stages['delivery'].detail)
        self.assertEqual(chain.stages['result'].status, 'active')
        self.assertEqual(chain.stages['build'].status, 'pending')
        self.assertEqual(chain.stages['continue'].status, 'pending')
        self.assertEqual(chain.attempt, ATTEMPT)
        self.assertEqual(chain.signature, 'b' * 64)
        self.assertEqual(chain.provider, 'dsh')
        self.assertEqual(chain.reason, '运行出错：boom')

        duplicate = chain.apply_repair(
            state='duplicate', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='运行出错：boom')

        self.assertFalse(duplicate)
        self.assertEqual(chain.stages['result'].status, 'active')
        self.assertEqual(chain.stages['delivery'].status, 'done')

    def test_new_attempt_replaces_the_previous_chain_and_non_watchable_skips_tail(self):
        chain = RepairChain()
        chain.apply_repair(
            state='dsh_started', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='旧故障')
        chain.apply_result('fixed')

        chain.apply_repair(
            state='dsh_credentials_missing', provider='dsh', attempt='c' * 32,
            receipt=f'C:/repairs/{"d" * 64}.json', reason='新故障')

        self.assertEqual(chain.attempt, 'c' * 32)
        self.assertEqual(chain.stages['failure'].detail, '新故障')
        self.assertEqual(chain.stages['delivery'].status, 'failed')
        self.assertIn('DSH 缺少模型凭据', chain.stages['delivery'].detail)
        for key in ('result', 'build', 'continue'):
            self.assertEqual(chain.stages[key].status, 'skipped')
        self.assertEqual(chain.stages['result'].detail, '排障未启动')

    def test_skipped_repair_shows_disabled_or_unmatched_rule(self):
        chain = RepairChain()
        chain.apply_skipped(reason='不认识的异常', provider='dsh', enabled=False)
        self.assertEqual(chain.stages['failure'].status, 'done')
        self.assertEqual(chain.stages['delivery'].status, 'skipped')
        self.assertEqual(chain.stages['delivery'].detail, '自动排障已关闭')
        self.assertEqual(chain.stages['build'].status, 'skipped')

        chain.apply_skipped(reason='不认识的异常', provider='dsh', enabled=True)
        self.assertEqual(chain.stages['delivery'].detail, '未命中自动排障规则或转交记录失败')
        self.assertEqual(chain.stages['result'].status, 'skipped')

    def test_fixed_outcome_prepares_build_and_other_outcomes_skip_tail(self):
        chain = RepairChain()
        chain.capture_failure('boom', 'dsh')
        chain.apply_repair(
            state='dsh_started', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='boom')

        chain.apply_result('fixed')
        self.assertEqual(chain.stages['result'].status, 'done')
        self.assertEqual(chain.stages['result'].detail, '已修复')
        self.assertEqual(chain.stages['build'].status, 'pending')
        self.assertEqual(chain.stages['continue'].status, 'pending')

        chain.apply_result('blocked')
        self.assertEqual(chain.stages['result'].status, 'failed')
        self.assertEqual(chain.stages['build'].status, 'skipped')
        self.assertEqual(chain.stages['continue'].status, 'skipped')

        chain.apply_result('unreproduced')
        self.assertEqual(chain.stages['result'].status, 'skipped')

        chain.apply_result('')
        self.assertEqual(chain.stages['result'].status, 'failed')
        self.assertEqual(chain.stages['result'].detail, '等待修复结果超时')
        self.assertEqual(chain.stages['build'].status, 'skipped')

    def test_result_error_and_build_lifecycle(self):
        chain = RepairChain()
        chain.capture_failure('boom', 'dsh')
        chain.apply_repair(
            state='dsh_started', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='boom')
        chain.result_error('读取失败')
        self.assertEqual(chain.stages['result'].status, 'failed')
        self.assertEqual(chain.stages['build'].status, 'skipped')

        completed = RepairChain()
        completed.capture_failure('boom', 'dsh')
        completed.apply_repair(
            state='dsh_started', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='boom')
        completed.apply_result('fixed')
        completed.start_build()
        self.assertEqual(completed.stages['build'].status, 'active')
        completed.launching()
        self.assertEqual(completed.stages['build'].status, 'done')
        self.assertEqual(completed.stages['continue'].status, 'active')
        completed.continue_done()
        self.assertEqual(completed.stages['continue'].status, 'done')
        self.assertEqual(completed.stages['continue'].detail, '自动继续已启动')

        failed = RepairChain()
        failed.capture_failure('boom', 'dsh')
        failed.apply_repair(
            state='dsh_started', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='boom')
        failed.apply_result('fixed')
        failed.start_build()
        failed.build_failed('测试失败')
        self.assertEqual(failed.stages['build'].status, 'failed')
        self.assertEqual(failed.stages['continue'].status, 'skipped')

        cancelled = RepairChain()
        cancelled.capture_failure('boom', 'dsh')
        cancelled.apply_repair(
            state='dsh_started', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='boom')
        cancelled.apply_result('fixed')
        cancelled.start_build()
        cancelled.build_done()
        cancelled.skip_auto_continue('已取消自动继续')
        self.assertEqual(cancelled.stages['build'].status, 'done')
        self.assertEqual(cancelled.stages['continue'].status, 'skipped')
        self.assertEqual(cancelled.stages['continue'].detail, '已取消自动继续')

    def test_recover_interrupted_marks_unfinished_work(self):
        waiting = RepairChain()
        waiting.capture_failure('boom', 'dsh')
        waiting.apply_repair(
            state='dsh_started', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='boom')
        self.assertTrue(waiting.recover_interrupted())
        self.assertEqual(waiting.stages['result'].status, 'failed')
        self.assertIn('应用重启', waiting.stages['result'].detail)
        self.assertEqual(waiting.stages['build'].status, 'skipped')
        self.assertFalse(waiting.recover_interrupted())

        building = RepairChain()
        building.capture_failure('boom', 'dsh')
        building.apply_repair(
            state='dsh_started', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='boom')
        building.apply_result('fixed')
        building.start_build()
        self.assertTrue(building.recover_interrupted())
        self.assertEqual(building.stages['build'].status, 'failed')
        self.assertEqual(building.stages['continue'].status, 'skipped')

        resuming = RepairChain()
        resuming.capture_failure('boom', 'dsh')
        resuming.apply_repair(
            state='dsh_started', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='boom')
        resuming.apply_result('fixed')
        resuming.start_build()
        resuming.launching()
        self.assertTrue(resuming.recover_interrupted())
        self.assertEqual(resuming.stages['continue'].status, 'failed')
        self.assertEqual(resuming.stages['build'].status, 'done')

    def test_round_trip_persistence_and_corrupt_files(self):
        chain = RepairChain()
        chain.capture_failure('boom', 'dsh')
        chain.apply_repair(
            state='dsh_started', provider='dsh', attempt=ATTEMPT, receipt=RECEIPT,
            reason='boom')
        chain.apply_result('fixed')
        chain.start_build()
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = directory / 'repair_chain.json'
            save_repair_chain(path, chain)
            loaded = load_repair_chain(path)
            self.assertEqual(loaded.to_dict(), chain.to_dict())
            self.assertEqual([item.name for item in directory.iterdir()], ['repair_chain.json'])

            path.write_text('{not valid json', encoding='utf-8')
            empty = load_repair_chain(path)
            self.assertEqual(empty.attempt, '')
            self.assertTrue(all(stage.status == 'pending' for stage in empty.stages.values()))

            missing = load_repair_chain(directory / 'missing.json')
            self.assertEqual(missing.attempt, '')
            self.assertTrue(all(stage.status == 'pending' for stage in missing.stages.values()))

    def test_chain_state_path_uses_local_appdata(self):
        with TemporaryDirectory() as temporary:
            with patch.dict('os.environ', {'LOCALAPPDATA': temporary}):
                self.assertEqual(
                    chain_state_path(), Path(temporary) / 'CourseBot' / 'repair_chain.json')

    def test_old_config_enables_the_monitor_overlay_by_default(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'config.json'
            path.write_text(json.dumps({'auto_repair': True, 'dry_run': True}), encoding='utf-8')
            settings = Settings.load(path)
        self.assertTrue(settings.monitor_overlay)
        self.assertTrue(settings.auto_repair)
        self.assertTrue(settings.dry_run)


if __name__ == '__main__':
    unittest.main()
