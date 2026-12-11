import XCTest
@testable import LlungUI

final class MarkdownTests: XCTestCase {
    func testParagraphsKeepTheirLineBreaks() {
        XCTAssertEqual(
            parseMarkdown("one\ntwo\n\nthree"),
            [.paragraph("one\ntwo"), .paragraph("three")]
        )
        XCTAssertEqual(parseMarkdown(""), [])
        XCTAssertEqual(parseMarkdown("\n\n"), [])
    }

    func testFencedCodeWithLanguage() {
        let source = "before\n```python\nx = 1\n\nprint(x)\n```\nafter"
        XCTAssertEqual(parseMarkdown(source), [
            .paragraph("before"),
            .code(language: "python", text: "x = 1\n\nprint(x)"),
            .paragraph("after"),
        ])
    }

    func testAnOpenFenceRunsToTheEnd() {
        XCTAssertEqual(
            parseMarkdown("```\n# not a heading\n- not a list"),
            [.code(language: "", text: "# not a heading\n- not a list")]
        )
    }

    func testALongerFenceHoldsAShorterOne() {
        XCTAssertEqual(
            parseMarkdown("````md\n```\ninner\n```\n````"),
            [.code(language: "md", text: "```\ninner\n```")]
        )
    }

    func testHeadingsNeedASpace() {
        XCTAssertEqual(parseMarkdown("## Title"), [.heading(level: 2, text: "Title")])
        XCTAssertEqual(parseMarkdown("#hashtag"), [.paragraph("#hashtag")])
        XCTAssertEqual(parseMarkdown("####### seven"), [.paragraph("####### seven")])
    }

    func testListsWithNestingNumbersAndContinuations() {
        let source = "- one\n  - nested\n    carried on\n- two\n\n1. first\n2) second"
        XCTAssertEqual(parseMarkdown(source), [
            .list([
                MarkdownListItem(depth: 0, marker: "-", text: "one"),
                MarkdownListItem(depth: 1, marker: "-", text: "nested carried on"),
                MarkdownListItem(depth: 0, marker: "-", text: "two"),
            ]),
            .list([
                MarkdownListItem(depth: 0, marker: "1.", text: "first"),
                MarkdownListItem(depth: 0, marker: "2)", text: "second"),
            ]),
        ])
    }

    func testEmphasisAndDashesAreNotLists() {
        XCTAssertEqual(parseMarkdown("*emphasis* here"), [.paragraph("*emphasis* here")])
        XCTAssertEqual(parseMarkdown("-5 degrees"), [.paragraph("-5 degrees")])
        XCTAssertEqual(parseMarkdown("3.14 is pi"), [.paragraph("3.14 is pi")])
    }

    func testQuotesRulesAndTables() {
        XCTAssertEqual(parseMarkdown("> a\n> b\nc"), [.quote("a\nb"), .paragraph("c")])
        XCTAssertEqual(parseMarkdown("---"), [.rule])
        XCTAssertEqual(parseMarkdown("a\n---"), [.paragraph("a\n---")])
        XCTAssertEqual(
            parseMarkdown("| a | b |\n|---|:-:|\n| 1 | 2 |\n| 3 |  |\nend"),
            [.table(header: ["a", "b"], rows: [["1", "2"], ["3", ""]]), .paragraph("end")]
        )
        // A pipe without a separator row is text.
        XCTAssertEqual(parseMarkdown("a | b"), [.paragraph("a | b")])
    }

    func testInlineMarkupKeepsNewlinesAndSurvivesOddInput() {
        XCTAssertEqual(String(inlineMarkdown("**bold** and `code`").characters), "bold and code")
        XCTAssertEqual(String(inlineMarkdown("line one\nline two").characters), "line one\nline two")
        XCTAssertEqual(String(inlineMarkdown("unclosed **bold").characters), "unclosed **bold")
    }
}
