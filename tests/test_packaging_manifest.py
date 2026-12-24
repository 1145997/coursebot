"""打包清单必须声明 Windows 10/11，避免冻结环境把系统版本报告为兼容模式。"""
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


MANIFEST_PATH = Path(__file__).resolve().parents[1] / "packaging" / "coursebot.manifest"
COMPATIBILITY_NS = "urn:schemas-microsoft-com:compatibility.v1"
WINDOWS_10_11_GUID = "{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"


class PackagingManifestTests(unittest.TestCase):
    def test_manifest_declares_windows_10_or_11_support(self):
        # PyInstaller embeds this file. Without the supportedOS GUID, frozen
        # GetVersionEx (and sys.getwindowsversion) report build 9200, so the
        # capture-exclusion version gate never enables WDA_EXCLUDEFROMCAPTURE.
        root = ET.parse(MANIFEST_PATH).getroot()
        ids = {
            node.get("Id", "").lower()
            for node in root.findall(f".//{{{COMPATIBILITY_NS}}}supportedOS")
        }
        self.assertIn(WINDOWS_10_11_GUID.lower(), ids)
