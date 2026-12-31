import unittest
from dmpm.runtime_lock import RuntimeLock, validate_lock

class RuntimeLockTests(unittest.TestCase):
    def lock(self, **kw):
        base=dict(schema_version="1",python_version="3.14",platform="Windows",
            dependencies_hash="a"*64,package_lock="lock-sha",git_commit="b"*40,
            command="python run.py",input_hash="c"*64,env_hash="d"*64)
        base.update(kw)
        return RuntimeLock(**base)
    def test_valid_and_stable(self):
        self.assertEqual(validate_lock(self.lock()), validate_lock(self.lock()))
    def test_unlocked_or_secret_rejected(self):
        with self.assertRaises(ValueError): validate_lock(self.lock(status="UNLOCKED"))
        with self.assertRaises(ValueError): validate_lock(self.lock(command="python --token=bad"))

if __name__=="__main__": unittest.main()
