import Foundation
import LlungKit

/// The calls the app makes into the core. `LlungClient` is the real
/// one; tests supply their own.
public protocol ChatClient: AnyObject, Sendable {
    func submit(_ line: String) throws
    func register(name: String, avatarPath: String?) throws
    func spawnAgent(_ name: String, terms: [String]) throws
    func stopAgents(_ agent: String?) throws
    func answer(_ answer: PermissionAnswerDto) throws
    func answerRemote(requestId: String, _ answer: PermissionAnswerDto) throws
    func storeKey(_ provider: String, key: String) throws
    func deleteKey(_ provider: String) throws
    func snapshot() throws -> ClientSnapshot
    func requestHistory(limit: UInt32) throws
    func image(cid: String) throws -> Data?
    func keyStatus() throws -> [KeyStatusDto]
    func modelServerStatus() throws -> ModelServerStatusDto?
    @discardableResult func shutdownAndWait(seconds: UInt64) -> Bool
}

extension LlungClient: ChatClient {}
