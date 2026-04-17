"""
GitHub 同步工具
处理代码提交、推送、创建 PR
"""

import os
import subprocess
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import json

import anthropic


class GitHubSync:
    """GitHub 同步工具 - 使用 git 命令行同步更改"""

    def __init__(self, repo_path: Optional[str] = None, remote: str = "origin"):
        self.repo_path = Path(repo_path) if repo_path else Path.cwd()
        self.remote = remote

    def run_git(self, *args) -> Tuple[int, str, str]:
        """运行 git 命令"""
        result = subprocess.run(
            ["git"] + list(args),
            cwd=self.repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return result.returncode, result.stdout, result.stderr

    def status(self) -> Dict[str, Any]:
        """获取仓库状态"""
        code, stdout, stderr = self.run_git("status", "--porcelain")
        lines = stdout.strip().split("\n")
        changed = [line for line in lines if line.strip()]
        return {
            "changed_files": changed,
            "num_changed": len(changed),
            "clean": len(changed) == 0,
        }

    def current_branch(self) -> str:
        """获取当前分支"""
        code, stdout, stderr = self.run_git("branch", "--show-current")
        return stdout.strip()

    def list_branches(self) -> List[str]:
        """列出所有分支"""
        code, stdout, stderr = self.run_git("branch")
        branches = []
        for line in stdout.strip().split("\n"):
            line = line.strip()
            if line.startswith("*"):
                branches.append(line[1:].strip())
            elif line:
                branches.append(line)
        return branches

    def create_branch(self, branch_name: str) -> bool:
        """创建新分支"""
        code, stdout, stderr = self.run_git("checkout", "-b", branch_name)
        return code == 0

    def checkout(self, branch_name: str) -> bool:
        """切换分支"""
        code, stdout, stderr = self.run_git("checkout", branch_name)
        return code == 0

    def add(self, files: List[str]) -> bool:
        """添加文件到 staging"""
        code, stdout, stderr = self.run_git("add", *files)
        return code == 0

    def commit(self, message: str) -> bool:
        """提交更改"""
        code, stdout, stderr = self.run_git("commit", "-m", message)
        return code == 0

    def push(self, branch_name: Optional[str] = None, set_upstream: bool = True) -> bool:
        """推送分支"""
        if branch_name is None:
            branch_name = self.current_branch()
        args = ["push", self.remote, branch_name]
        if set_upstream:
            args.insert(1, "--set-upstream")
        code, stdout, stderr = self.run_git(*args)
        return code == 0

    def pull(self, branch_name: Optional[str] = None) -> bool:
        """拉取更改"""
        if branch_name is None:
            branch_name = self.current_branch()
        code, stdout, stderr = self.run_git("pull", self.remote, branch_name)
        return code == 0

    def diff(self, file_path: Optional[str] = None) -> str:
        """获取 diff"""
        args = ["diff"]
        if file_path:
            args.append(file_path)
        code, stdout, stderr = self.run_git(*args)
        return stdout

    def log(self, n: int = 10) -> List[Dict[str, str]]:
        """获取最近提交"""
        code, stdout, stderr = self.run_git(
            "log", f"-{n}", "--pretty=format:%h|%an|%ad|%s", "--date=short"
        )
        commits = []
        for line in stdout.strip().split("\n"):
            if line:
                parts = line.split("|", 3)
                if len(parts) == 4:
                    commits.append({
                        "hash": parts[0],
                        "author": parts[1],
                        "date": parts[2],
                        "message": parts[3],
                    })
        return commits

    def commit_changes(self, message: str, files: Optional[List[str]] = None) -> bool:
        """提交所有更改"""
        if files:
            self.add(files)
        else:
            self.add(["."])
        return self.commit(message)

    def validate_remote(self) -> bool:
        """验证远程仓库可访问"""
        code, stdout, stderr = self.run_git("remote", "-v")
        return code == 0 and self.remote in stdout

    def get_remote_url(self) -> Optional[str]:
        """获取远程仓库 URL"""
        code, stdout, stderr = self.run_git("remote", "get-url", self.remote)
        if code == 0:
            return stdout.strip()
        return None
