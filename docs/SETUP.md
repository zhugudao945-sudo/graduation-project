# 安装配置说明

## 环境要求

- Python 3.8 或更高版本
- PyTorch 2.0 或更高版本（深度学习模型）
- 推荐使用虚拟环境

## 安装步骤

### 1. 克隆/下载项目

```bash
git clone https://github.com/zhugudao945-sudo/graduation-project.git
cd graduation-project
```

### 2. 创建虚拟环境

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
# 如果需要完整依赖包括优化和文档处理
pip install -r requirements-complete.txt
```

### 4. 检查环境

```bash
python scripts/setup_env.py --check
```

如果所有检查都通过，说明环境配置成功。

## 数据准备

确保 `数据.csv` 文件位于项目根目录。该文件应包含：

- 温度测点数据
- 气体浓度数据（CO, C2H4, 等）
- 标签/预测目标

## Claude Managed Agent 配置

本项目配置了 Managed Agent 用于持续优化模型：

### Agent 配置位置

- `.claude/agent.json` - Agent 配置
- `.claude/settings.json` - Claude Code 设置

### 获取 GitHub MCP 凭证

1. 访问 https://github.com/settings/developers
2. 点击 **New OAuth App**
3. 填写：
   - Application name: `煤自燃预测优化助手 MCP`
   - Homepage URL: `http://localhost:3000`
   - Authorization callback URL: `http://localhost:8484/oauth/callback`
4. 注册后复制 Client ID 和 Client Secret
5. 使用 Claude CLI 添加到 vault：
   ```bash
   claude vault create coal-spontaneous-combustion
   claude vault set coal-spontaneous-combustion GITHUB_PAT=<your-PAT>
   claude vault set coal-spontaneous-combustion GITHUB_MCP_CLIENT_ID=<client-id>
   claude vault set coal-spontaneous-combustion GITHUB_MCP_CLIENT_SECRET=<client-secret>
   ```

## 运行 Web 应用

```bash
python app.py
```

应用将在 `http://localhost:5000` 启动。
