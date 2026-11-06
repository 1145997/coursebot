"""Task and ordinary video attachments must keep their own completion rules."""
import unittest

from coursebot.accessibility import AccessibleNode as N, BrowserAccessibility, snapshot_from_tree
from coursebot.course_state import Action, CourseController


def attachment(number, marker=None, heading=True):
    top = 450 + (number-1)*1200
    player = N('视频播放器',automation_id='video',token=f'v{number}',
        bounds=(264,top+50,1743,top+880),children=[
            N('播放视频',role='button',token=f'play{number}')])
    document = N(kind='DocumentControl',token=f'doc{number}',children=[player])
    children = []
    if marker is not None:
        children.append(N(marker,token=f'm{number}'))
    children.append(document)
    if heading:
        children.append(N('知识点',role='heading'))
    return N(token=f'attachment{number}',bounds=(263,top,1745,top+1180),children=children)


def tree(*attachments):
    return N(kind='DocumentControl',value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=c&chapterId=p',
        children=[N(automation_id='mainid',children=[N(automation_id='pageDiv',children=list(attachments))])])


class MixedVideoTaskTests(unittest.TestCase):
    def test_marked_and_unmarked_attachments_do_not_share_task_state(self):
        snapshot = snapshot_from_tree(tree(attachment(1,'任务点未完成'),attachment(2)))
        self.assertEqual([v.task_required for v in snapshot.videos],[True,False])
        self.assertEqual([v.completed for v in snapshot.videos],[False,None])
        self.assertEqual(CourseController().decide(snapshot,0).token,'play1')

    def test_completed_marked_video_does_not_complete_ordinary_video(self):
        snapshot = snapshot_from_tree(tree(attachment(1,'任务点已完成'),attachment(2)))
        self.assertTrue(snapshot.videos[0].finished)
        self.assertFalse(snapshot.videos[1].finished)
        self.assertEqual(CourseController().decide(snapshot,0).token,'play2')
        self.assertIsNotNone(snapshot.navigation_block(False))

    def test_unknown_local_marker_cannot_be_treated_as_ordinary_video(self):
        snapshot = snapshot_from_tree(tree(attachment(1,'任务点未完成'),attachment(2,'任务点')))
        self.assertIsNone(snapshot.videos[1].completed)
        self.assertTrue(snapshot.videos[1].task_required)
        controller=CourseController();controller.decide(snapshot,0)
        self.assertEqual(controller.decide(snapshot,20).action,Action.STOP)

    def test_missing_attachment_boundary_or_knowledge_heading_remains_ambiguous(self):
        first,second=attachment(1,'任务点未完成'),attachment(2,heading=False)
        for root in (tree(first,second),tree(N(children=[first,attachment(2)]))):
            snapshot=snapshot_from_tree(root)
            self.assertIsNot(snapshot.videos[1].task_required,False)
            self.assertIsNone(snapshot.videos[1].completed)

    def test_incomplete_tree_never_confirms_unmarked_attachment(self):
        snapshot=snapshot_from_tree(tree(attachment(1,'任务点未完成'),attachment(2)),complete=False)
        self.assertFalse(snapshot.complete)
        self.assertIsNone(snapshot.videos[1].task_required)

    def test_two_task_attachments_keep_independent_status(self):
        snapshot=snapshot_from_tree(tree(attachment(1,'任务点已完成'),attachment(2,'任务点未完成')))
        self.assertEqual([v.completed for v in snapshot.videos],[True,False])
        self.assertEqual([v.task_required for v in snapshot.videos],[True,True])

    def test_diagnostic_preserves_parentage_without_auth_query(self):
        reader=object.__new__(BrowserAccessibility)
        reader.last_tree=tree(attachment(1,'任务点未完成'),attachment(2))
        diagnostic=reader.diagnostic_tree()
        node=next(n for n in diagnostic['nodes'] if n['token']=='play2')
        self.assertEqual(node['parent'],'v2')
        self.assertGreater(node['depth'],0)
        self.assertNotIn('chapterId',diagnostic['nodes'][0]['value'])


if __name__=='__main__':unittest.main()
