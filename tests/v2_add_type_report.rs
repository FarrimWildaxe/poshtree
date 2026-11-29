//! Public-API tests for the standalone v2 `Add-Type` report.

#![cfg(feature = "v2")]

use poshtree::v2::analysis::{
    AddTypeReason, AddTypeResource, AddTypeSite, ArgumentReason, ContextFrame, ContextKind,
    ContextStatus, HypothesisReason, LiteralOrigin, RegionKind,
};
use poshtree::v2::{
    analyze_add_type, parse, AddTypeError, AddTypeOptions, AddTypeReport, CSharpMemberDef,
    LexError, NodeKind, ParseError, Span,
};

fn site_spans(site: &AddTypeSite) -> (Span, Span, Option<Span>, Option<Span>) {
    (
        site.command_span(),
        site.name_span(),
        site.argument_span(),
        site.parameter_span(),
    )
}

fn context_frames(context: &[ContextFrame]) -> Vec<(&ContextKind, Span, ContextStatus)> {
    context
        .iter()
        .map(|frame| (frame.kind(), frame.span(), frame.status()))
        .collect()
}

fn literal_spans(origin: &LiteralOrigin) -> (Span, Span) {
    (origin.literal_span(), origin.body_span())
}

#[test]
fn report_owns_function_provenance_in_original_utf8_bytes_after_input_drop() {
    let snapshot = "\u{feff}function Ż { $Code='界'; Add-Type $cOdE }";
    let source = snapshot.to_owned();

    let report: AddTypeReport = analyze_add_type(&source, AddTypeOptions::default()).unwrap();
    drop(source);

    let [confirmed] = report.confirmed() else {
        panic!("expected one confirmation, got {:?}", report.confirmed());
    };
    let ([literal], [assignment], [reference]) = (
        confirmed.literal_origins(),
        confirmed.assignment_origins(),
        confirmed.reference_origins(),
    ) else {
        panic!("expected one literal, assignment and reference origin, got {confirmed:?}");
    };
    assert_eq!(
        (
            confirmed.raw_body(),
            assignment.raw_target(),
            reference.raw_name(),
        ),
        ("界", "$Code", "$cOdE")
    );
    let footprints = [
        ("command", confirmed.site().command_span()),
        ("literal", literal.literal_span()),
        ("body", literal.body_span()),
        ("assignment", assignment.assignment_span()),
        ("target", assignment.target_span()),
        ("value", assignment.value_span()),
        ("reference", reference.span()),
    ];
    assert_eq!(
        footprints.map(|(label, span)| (label, span, span.slice(snapshot))),
        [
            ("command", Span::new(30, 44), "Add-Type $cOdE"),
            ("literal", Span::new(23, 28), "'界'"),
            ("body", Span::new(24, 27), "界"),
            ("assignment", Span::new(17, 28), "$Code='界'"),
            ("target", Span::new(17, 22), "$Code"),
            ("value", Span::new(23, 28), "'界'"),
            ("reference", Span::new(39, 44), "$cOdE"),
        ]
    );
    assert_eq!(
        context_frames(confirmed.context()),
        [
            (
                &ContextKind::Script,
                Span::new(0, 46),
                ContextStatus::DiscoveryOnly,
            ),
            (
                &ContextKind::Function("Ż".into()),
                Span::new(3, 46),
                ContextStatus::Deferred,
            ),
        ]
    );
}

const CONDITIONAL_SOURCE: &str = "\u{feff}if ($p) { Add-Type 'é' }";
const CONDITIONAL_SITE: (Span, Span, Option<Span>, Option<Span>) = (
    Span { start: 13, end: 26 },
    Span { start: 13, end: 21 },
    Some(Span { start: 22, end: 26 }),
    None,
);
const CONDITIONAL_CONTEXT: [(&ContextKind, Span, ContextStatus); 1] = [(
    &ContextKind::Script,
    Span { start: 0, end: 28 },
    ContextStatus::DiscoveryOnly,
)];

#[track_caller]
fn assert_conditional_ordinary_findings(report: &AddTypeReport) {
    let ([unresolved], [gap]) = (report.unresolved(), report.coverage()) else {
        panic!("expected one unresolved site and one coverage gap, got {report:?}");
    };
    let reason = AddTypeReason::UnsupportedRegion(RegionKind::ControlFlow);
    assert_eq!(report.confirmed().len(), 0, "{:?}", report.confirmed());
    assert_eq!(
        (
            site_spans(unresolved.site()),
            unresolved.reason(),
            context_frames(unresolved.context()).as_slice(),
        ),
        (CONDITIONAL_SITE, reason, CONDITIONAL_CONTEXT.as_slice())
    );
    assert_eq!(
        (
            gap.span(),
            gap.reason(),
            context_frames(gap.context()).as_slice(),
        ),
        (Span::new(3, 28), reason, CONDITIONAL_CONTEXT.as_slice())
    );
}

#[test]
fn report_leaves_conditional_literal_unresolved_without_a_hypothesis_by_default() {
    let options = AddTypeOptions::default();

    let report = analyze_add_type(CONDITIONAL_SOURCE, options).unwrap();

    assert_conditional_ordinary_findings(&report);
    assert_eq!(report.hypotheses().len(), 0, "{:?}", report.hypotheses());
}

#[test]
fn report_with_hypotheses_enabled_adds_only_a_conditional_candidate() {
    let options = AddTypeOptions::default().with_conditional_hypotheses(true);

    let report = analyze_add_type(CONDITIONAL_SOURCE, options).unwrap();

    assert_conditional_ordinary_findings(&report);
    let [hypothesis] = report.hypotheses() else {
        panic!("expected one hypothesis, got {:?}", report.hypotheses());
    };
    assert_eq!(
        (
            site_spans(hypothesis.site()),
            hypothesis.reason(),
            hypothesis.raw_body(),
            context_frames(hypothesis.context()).as_slice(),
        ),
        (
            CONDITIONAL_SITE,
            HypothesisReason::ConditionalSite,
            "é",
            CONDITIONAL_CONTEXT.as_slice(),
        )
    );
    assert_eq!(
        (
            hypothesis
                .literal_origins()
                .iter()
                .map(literal_spans)
                .collect::<Vec<_>>(),
            hypothesis.assignment_origins(),
            hypothesis.reference_origins(),
        ),
        (
            vec![(Span::new(22, 26), Span::new(23, 25))],
            &[][..],
            &[][..]
        )
    );
}

#[test]
fn report_with_hypotheses_enabled_still_confirms_a_later_straight_line_site() {
    let source = "\u{feff}if ($p) { Add-Type 'é' }; Add-Type 'Z'";
    let options = AddTypeOptions::default().with_conditional_hypotheses(true);

    let report = analyze_add_type(source, options).unwrap();

    let ([confirmed], [hypothesis]) = (report.confirmed(), report.hypotheses()) else {
        panic!("expected one confirmation and one hypothesis, got {report:?}");
    };
    assert_eq!(
        (
            hypothesis.site().command_span(),
            confirmed.site().command_span(),
            confirmed.raw_body(),
            confirmed
                .literal_origins()
                .iter()
                .map(literal_spans)
                .collect::<Vec<_>>(),
        ),
        (
            Span::new(13, 26),
            Span::new(30, 42),
            "Z",
            vec![(Span::new(39, 42), Span::new(40, 41))],
        )
    );
}

#[test]
fn report_returns_separate_native_diagnostics_for_admitted_malformed_input() {
    let source = "\u{feff}param( <# Ż";

    let result = analyze_add_type(source, AddTypeOptions::default());

    let Err(AddTypeError::Syntax {
        lex_errors,
        parse_errors,
        ..
    }) = result
    else {
        panic!("expected native syntax diagnostics, got {result:?}");
    };
    // Present diagnostics from the lexer before those from the parser.
    assert_eq!(
        (lex_errors, parse_errors),
        (
            vec![LexError {
                span: Span::new(10, 15),
                message: "unterminated block comment".into(),
            }],
            vec![ParseError {
                span: Span::new(15, 15),
                message: "expected ')'".into(),
            }],
        )
    );
}

#[test]
fn report_preserves_native_lexer_unwind_order_instead_of_sorting_by_span() {
    let source = "\u{feff}\"$('Ż";

    let result = analyze_add_type(source, AddTypeOptions::default());

    let Err(AddTypeError::Syntax {
        lex_errors,
        parse_errors,
        ..
    }) = result
    else {
        panic!("expected native syntax diagnostics, got {result:?}");
    };
    assert_eq!(
        (lex_errors, parse_errors),
        (
            vec![
                LexError {
                    span: Span::new(6, 9),
                    message: "unterminated string".into(),
                },
                LexError {
                    span: Span::new(4, 9),
                    message: "unterminated subexpression in string".into(),
                },
                LexError {
                    span: Span::new(3, 9),
                    message: "unterminated string".into(),
                },
            ],
            vec![],
        )
    );
}

#[test]
fn report_refuses_oversize_malformed_input_before_reporting_syntax() {
    // The three BOM bytes push the input over the current byte ceiling.
    let source = format!("\u{feff}<#{}", " ".repeat(262_140));

    let result = analyze_add_type(&source, AddTypeOptions::default());

    let Err(AddTypeError::ResourceLimit {
        resource, limit, ..
    }) = result
    else {
        panic!("expected a resource refusal, got {result:?}");
    };
    assert_eq!(
        (source.len(), resource, limit),
        (262_145, AddTypeResource::SourceBytes, 262_144)
    );
}

const MEMBER_WITH_NAME: &str = "Add-Type -MemberDefinition 'X' -Name C";

#[test]
fn native_parser_keeps_member_definition_metadata_with_a_name_parameter() {
    let source = MEMBER_WITH_NAME;

    let parsed = parse(source);

    let mut metadata = Vec::new();
    parsed.script.walk(&mut |node| {
        if let NodeKind::CSharpMemberDef(definition) = &node.kind {
            metadata.push(definition.clone());
        }
    });
    assert_eq!(
        (parsed.errors, metadata),
        (
            vec![],
            vec![CSharpMemberDef {
                code: "X".into(),
                parameter: "memberdefinition".into(),
                code_span: Span::new(28, 29),
                imports: vec![],
                apis: vec![],
            }],
        )
    );
}

#[test]
fn report_leaves_member_definition_with_a_name_parameter_unconfirmed() {
    let source = MEMBER_WITH_NAME;

    let report = analyze_add_type(source, AddTypeOptions::default()).unwrap();

    let [unresolved] = report.unresolved() else {
        panic!(
            "expected one unresolved site, got {:?}",
            report.unresolved()
        );
    };
    assert_eq!(
        (
            report.confirmed().len(),
            site_spans(unresolved.site()),
            unresolved.reason(),
        ),
        (
            0,
            (Span::new(0, 38), Span::new(0, 8), None, None),
            AddTypeReason::InvalidArguments(ArgumentReason::ExtraElements),
        )
    );
}
