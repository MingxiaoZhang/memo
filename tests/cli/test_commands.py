"""
Unit tests for CLI commands.
"""

import argparse
import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from selective_forgetting.cli.commands import (
    format_memory,
    cmd_inspect,
    cmd_list,
    cmd_stats,
    cmd_remember,
    cmd_prune,
    main
)
from selective_forgetting.core.models import Memory


@pytest.fixture
def sample_memory():
    """Create a sample memory for testing"""
    return Memory.create(
        content="Test memory content",
        source="user_stated",
        confidence=0.9,
        tags=["test", "important"]
    )


class TestFormatMemory:
    """Tests for format_memory function"""

    def test_format_memory_basic(self, sample_memory):
        """Test basic memory formatting without metadata"""
        output = format_memory(sample_memory, include_metadata=False)

        assert "ID:" in output
        assert sample_memory.metadata.memory_id in output
        assert "Content: Test memory content" in output
        assert "Decay Score:" in output
        assert "Source: user_stated" in output
        assert "Confidence: 0.90" in output

        # Should not include these when include_metadata=False
        assert "Created:" not in output
        assert "Access Count:" not in output

    def test_format_memory_with_metadata(self, sample_memory):
        """Test memory formatting with full metadata"""
        output = format_memory(sample_memory, include_metadata=True)

        assert "ID:" in output
        assert "Content: Test memory content" in output
        assert "Created:" in output
        assert "Last Accessed:" in output
        assert "Access Count:" in output
        assert "Tags: test, important" in output
        assert "Superseded By: None" in output
        assert "Deleted: False" in output

    def test_format_memory_no_tags(self):
        """Test formatting memory with no tags"""
        memory = Memory.create(content="No tags", tags=[])
        output = format_memory(memory, include_metadata=True)

        assert "Tags: None" in output

    def test_format_memory_superseded(self):
        """Test formatting superseded memory"""
        memory = Memory.create(content="Old memory")
        other_id = "superseding-id-123"
        memory.metadata.supersede(other_id)

        output = format_memory(memory, include_metadata=True)
        assert f"Superseded By: {other_id}" in output

    def test_format_memory_deleted(self):
        """Test formatting deleted memory"""
        memory = Memory.create(content="Deleted memory")
        memory.metadata.mark_deleted()

        output = format_memory(memory, include_metadata=True)
        assert "Deleted: True" in output


class TestCmdInspect:
    """Tests for cmd_inspect command"""

    @patch('selective_forgetting.cli.commands.SelectiveForgettingAgent')
    def test_inspect_existing_memory(self, mock_agent_class, sample_memory, capsys):
        """Test inspecting an existing memory"""
        # Setup mock
        mock_agent = MagicMock()
        mock_agent.get_memory.return_value = sample_memory
        mock_agent_class.return_value = mock_agent

        # Create args
        args = argparse.Namespace(memory_id="test-id-123")

        # Run command
        result = cmd_inspect(args)

        # Verify
        assert result == 0
        mock_agent.get_memory.assert_called_once_with("test-id-123")

        captured = capsys.readouterr()
        assert "Test memory content" in captured.out
        assert "test-id-123" in captured.out or "ID:" in captured.out

    @patch('selective_forgetting.cli.commands.SelectiveForgettingAgent')
    def test_inspect_nonexistent_memory(self, mock_agent_class, capsys):
        """Test inspecting a non-existent memory"""
        mock_agent = MagicMock()
        mock_agent.get_memory.return_value = None
        mock_agent_class.return_value = mock_agent

        args = argparse.Namespace(memory_id="nonexistent")

        result = cmd_inspect(args)

        assert result == 1
        captured = capsys.readouterr()
        assert "not found" in captured.out.lower()


class TestCmdList:
    """Tests for cmd_list command"""

    @patch('selective_forgetting.cli.commands.SelectiveForgettingAgent')
    def test_list_memories(self, mock_agent_class, capsys):
        """Test listing memories"""
        # Create test memories
        mem1 = Memory.create(content="Memory 1")
        mem1.metadata.decay_score = 0.9
        mem2 = Memory.create(content="Memory 2")
        mem2.metadata.decay_score = 0.7
        mem3 = Memory.create(content="Memory 3")
        mem3.metadata.decay_score = 0.5

        mock_agent = MagicMock()
        mock_agent.get_all_memories.return_value = [mem1, mem2, mem3]
        mock_agent_class.return_value = mock_agent

        args = argparse.Namespace(min_score=0.0, include_deleted=False)

        result = cmd_list(args)

        assert result == 0
        mock_agent.get_all_memories.assert_called_once_with(
            include_deleted=False,
            min_decay_score=0.0
        )

        captured = capsys.readouterr()
        assert "Found 3 memories" in captured.out
        assert "Memory 1" in captured.out
        assert "Memory 2" in captured.out
        assert "Memory 3" in captured.out

    @patch('selective_forgetting.cli.commands.SelectiveForgettingAgent')
    def test_list_no_memories(self, mock_agent_class, capsys):
        """Test listing when no memories match"""
        mock_agent = MagicMock()
        mock_agent.get_all_memories.return_value = []
        mock_agent_class.return_value = mock_agent

        args = argparse.Namespace(min_score=0.5, include_deleted=False)

        result = cmd_list(args)

        assert result == 0
        captured = capsys.readouterr()
        assert "No memories found" in captured.out

    @patch('selective_forgetting.cli.commands.SelectiveForgettingAgent')
    def test_list_sorted_by_decay_score(self, mock_agent_class, capsys):
        """Test that list output is sorted by decay score descending"""
        mem1 = Memory.create(content="Low score")
        mem1.metadata.decay_score = 0.3
        mem2 = Memory.create(content="High score")
        mem2.metadata.decay_score = 0.9
        mem3 = Memory.create(content="Medium score")
        mem3.metadata.decay_score = 0.6

        mock_agent = MagicMock()
        # Return in random order
        mock_agent.get_all_memories.return_value = [mem1, mem2, mem3]
        mock_agent_class.return_value = mock_agent

        args = argparse.Namespace(min_score=0.0, include_deleted=False)

        result = cmd_list(args)

        assert result == 0
        captured = capsys.readouterr()

        # Verify order in output (High -> Medium -> Low)
        high_pos = captured.out.index("High score")
        medium_pos = captured.out.index("Medium score")
        low_pos = captured.out.index("Low score")

        assert high_pos < medium_pos < low_pos


class TestCmdStats:
    """Tests for cmd_stats command"""

    @patch('selective_forgetting.cli.commands.SelectiveForgettingAgent')
    def test_stats_with_memories(self, mock_agent_class, capsys):
        """Test stats command with memories"""
        # Create memories with different scores
        mem1 = Memory.create(content="High")
        mem1.metadata.decay_score = 0.8
        mem2 = Memory.create(content="Medium")
        mem2.metadata.decay_score = 0.5
        mem3 = Memory.create(content="Low")
        mem3.metadata.decay_score = 0.2
        deleted_mem = Memory.create(content="Deleted")
        deleted_mem.metadata.decay_score = 0.9
        deleted_mem.metadata.mark_deleted()

        mock_agent = MagicMock()
        mock_agent.count_memories.side_effect = lambda include_deleted: 4 if include_deleted else 3
        mock_agent.get_all_memories.return_value = [mem1, mem2, mem3]
        mock_agent_class.return_value = mock_agent

        args = argparse.Namespace()

        result = cmd_stats(args)

        assert result == 0
        captured = capsys.readouterr()

        assert "Total Memories: 4" in captured.out
        assert "Active Memories: 3" in captured.out
        assert "Deleted Memories: 1" in captured.out
        assert "High (≥0.7): 1" in captured.out
        assert "Medium (0.3-0.7): 1" in captured.out
        assert "Low (<0.3): 1" in captured.out
        assert "Average:" in captured.out

    @patch('selective_forgetting.cli.commands.SelectiveForgettingAgent')
    def test_stats_empty_store(self, mock_agent_class, capsys):
        """Test stats command with empty store"""
        mock_agent = MagicMock()
        mock_agent.count_memories.return_value = 0
        mock_agent.get_all_memories.return_value = []
        mock_agent_class.return_value = mock_agent

        args = argparse.Namespace()

        result = cmd_stats(args)

        assert result == 0
        captured = capsys.readouterr()

        assert "Total Memories: 0" in captured.out
        assert "Average: 0.000" in captured.out


class TestCmdRemember:
    """Tests for cmd_remember command"""

    @patch('selective_forgetting.cli.commands.SelectiveForgettingAgent')
    def test_remember_basic(self, mock_agent_class, capsys):
        """Test storing a basic memory"""
        mock_agent = MagicMock()
        mock_agent.remember = AsyncMock(return_value="new-memory-id-123")
        mock_agent_class.return_value = mock_agent

        args = argparse.Namespace(
            text="Test memory",
            source="user_stated",
            tags=None,
            confidence=None
        )

        result = cmd_remember(args)

        assert result == 0
        mock_agent.remember.assert_called_once()
        call_kwargs = mock_agent.remember.call_args[1]
        assert call_kwargs["content"] == "Test memory"
        assert call_kwargs["source"] == "user_stated"

    @patch('selective_forgetting.cli.commands.SelectiveForgettingAgent')
    def test_remember_with_tags(self, mock_agent_class):
        """Test storing a memory with tags"""
        mock_agent = MagicMock()
        mock_agent.remember = AsyncMock(return_value="new-id")
        mock_agent_class.return_value = mock_agent

        args = argparse.Namespace(
            text="Test memory",
            source="inferred",
            tags="important, work, urgent",
            confidence=0.95
        )

        result = cmd_remember(args)

        assert result == 0
        call_kwargs = mock_agent.remember.call_args[1]
        assert call_kwargs["tags"] == ["important", "work", "urgent"]
        assert call_kwargs["confidence"] == 0.95


class TestCmdPrune:
    """Tests for cmd_prune command"""

    @patch('selective_forgetting.cli.commands.run_prune_once')
    def test_prune_normal(self, mock_prune, capsys):
        """Test normal prune cycle"""
        # Create mock report
        mock_report = MagicMock()
        mock_report.cycle_id = "test-cycle-123"
        mock_report.duration_seconds = 2.5
        mock_report.memories_scanned = 100
        mock_report.scores_updated = 100
        mock_report.conflicts_found = 5
        mock_report.memories_pruned = 3
        mock_report.memories_flagged_for_review = 2

        mock_prune.return_value = mock_report

        args = argparse.Namespace(dry_run=False)

        result = cmd_prune(args)

        assert result == 0
        mock_prune.assert_called_once_with(dry_run=False)

        captured = capsys.readouterr()
        assert "Prune Cycle Report" in captured.out
        assert "test-cycle-123" in captured.out
        assert "2.50s" in captured.out
        assert "100" in captured.out  # scanned
        assert "3" in captured.out   # pruned

    @patch('selective_forgetting.cli.commands.run_prune_once')
    def test_prune_dry_run(self, mock_prune, capsys):
        """Test dry run prune cycle"""
        mock_report = MagicMock()
        mock_report.cycle_id = "dry-run-cycle"
        mock_report.duration_seconds = 1.0
        mock_report.memories_scanned = 50
        mock_report.scores_updated = 0
        mock_report.conflicts_found = 0
        mock_report.memories_pruned = 0
        mock_report.memories_flagged_for_review = 0

        mock_prune.return_value = mock_report

        args = argparse.Namespace(dry_run=True)

        result = cmd_prune(args)

        assert result == 0
        mock_prune.assert_called_once_with(dry_run=True)

        captured = capsys.readouterr()
        assert "DRY RUN" in captured.out
        assert "No changes were made" in captured.out


class TestMain:
    """Tests for main CLI entry point"""

    def test_main_no_command(self, capsys):
        """Test main with no command shows help"""
        with patch('sys.argv', ['sf-memory']):
            result = main()
            assert result == 1

    @patch('selective_forgetting.cli.commands.SelectiveForgettingAgent')
    def test_main_stats_command(self, mock_agent_class):
        """Test main with stats command"""
        mock_agent = MagicMock()
        mock_agent.count_memories.return_value = 0
        mock_agent.get_all_memories.return_value = []
        mock_agent_class.return_value = mock_agent

        with patch('sys.argv', ['sf-memory', 'stats']):
            result = main()
            assert result == 0

    @patch('selective_forgetting.cli.commands.SelectiveForgettingAgent')
    def test_main_list_command(self, mock_agent_class):
        """Test main with list command"""
        mock_agent = MagicMock()
        mock_agent.get_all_memories.return_value = []
        mock_agent_class.return_value = mock_agent

        with patch('sys.argv', ['sf-memory', 'list', '--min-score', '0.5']):
            result = main()
            assert result == 0
            mock_agent.get_all_memories.assert_called_once()
