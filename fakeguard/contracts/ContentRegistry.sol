// SPDX-License-Identifier: MIT
pragma solidity 0.8.19;

/// @title ContentRegistry
/// @notice Stores SHA-256 fingerprints of analysed content with the risk score
///         at analysis time. Records are write-once: a hash cannot be overwritten.
contract ContentRegistry {
    struct Record {
        address submitter;
        uint64 timestamp;
        uint8 riskScore;
        string contentType;
        bool exists;
    }

    mapping(bytes32 => Record) private records;
    uint256 public totalRecords;

    event ContentRegistered(
        bytes32 indexed contentHash,
        address indexed submitter,
        uint8 riskScore,
        string contentType,
        uint64 timestamp
    );

    function register(bytes32 contentHash, uint8 riskScore, string memory contentType) external {
        require(!records[contentHash].exists, "Already registered");
        require(riskScore <= 100, "Invalid risk score");
        records[contentHash] = Record(msg.sender, uint64(block.timestamp), riskScore, contentType, true);
        totalRecords += 1;
        emit ContentRegistered(contentHash, msg.sender, riskScore, contentType, uint64(block.timestamp));
    }

    function verify(bytes32 contentHash)
        external
        view
        returns (bool exists, address submitter, uint64 timestamp, uint8 riskScore, string memory contentType)
    {
        Record storage r = records[contentHash];
        return (r.exists, r.submitter, r.timestamp, r.riskScore, r.contentType);
    }
}
