#=========================================================================================
# Licence, Reference and Credits
#=========================================================================================
__copyright__ = "Copyright (C) CCPN project (https://www.ccpn.ac.uk) 2014 - 2024"
__credits__ = ("Ed Brooksbank, Morgan Hayward, Victoria A Higman, Luca Mureddu, Eliza Płoskoń",
               "Timothy J Ragan, Brian O Smith, Daniel Thompson",
               "Gary S Thompson & Geerten W Vuister")
__licence__ = ("CCPN licence. See https://ccpn.ac.uk/software/licensing/")
__reference__ = ("Skinner, S.P., Fogh, R.H., Boucher, W., Ragan, T.J., Mureddu, L.G., & Vuister, G.W.",
                 "CcpNmr AnalysisAssign: a flexible platform for integrated NMR analysis",
                 "J.Biomol.Nmr (2016), 66, 111-124, https://doi.org/10.1007/s10858-016-0060-y")
#=========================================================================================
# Last code modification
#=========================================================================================
__modifiedBy__ = "$modifiedBy: Luca Mureddu $"
__dateModified__ = "$dateModified: 2024-12-13 20:47:44 +0000 (Fri, December 13, 2024) $"
__version__ = "$Revision: 3.2.11 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2020-05-15 09:30:25 +0000 (Fri, May 15, 2020) $"
#=========================================================================================
# Start of code
#=========================================================================================


#  1D namespaces for creating the Screening MatchesDataFrame  column headers/

## Prefixes
_ = '_'
Reference = 'Reference'                                 # Prefix: Used to create and query headers, e.g. when un-linking matches
Control = 'Control'                                     # Prefix: Used to create and query headers when un-linking matches
Target = 'Target'                                       # Prefix: Used to create and query headers when un-linking matches
Displacer = 'Displacer'
Sample = 'Sample'
Substance = 'Substance'
Samples = f'{Sample}s'
Substances = f'{Substance}s'

Reference_ = Reference+_                                 # Prefix: Used to create and query headers, e.g. when un-linking matches
Control_ = Control+_                                     # Prefix: Used to create and query headers when un-linking matches
Target_ = Target+_                                      # Prefix: Used to create and query headers when un-linking matches
Displacer_ = Displacer+_
Sample_ = Sample+_
SpectrumHit_ = 'SpectrumHit_'
ExperimentType_ = 'ExperimentType_'
Serial = 'Serial_'
SpectrumGroup_ = 'SpectrumGroup_'

SingleMatches = 'Single Matches'
## Suffixes
Name = 'Name'
Pid = 'Pid'
SNR = 'SNR'
Substance_ = Substance+_
PeakList = 'PeakList'
Peak = 'Peak'
Matches1Dname = 'matches1D'
DataTableType = 'DataTable_Type'
_HitAnalysisSourcePipeline= '_HitAnalysisSourcePipeline'
HitAnalysisSettings= 'Hit_Analysis_Settings'
SGDataPaths = 'SpectrumGroupDataPaths'
SGpids = 'SpectrumGroupPids'
DSkey = 'ScreeningMatchingDataTable'                                 # -> str   | Private. key identifier for Data object including uuid
_ID = '_ID'                                               # -> str.  | Private. Used to create a unique row identifier
_IsPlaceHolder = '_isPlaceHolder'                             # -> bool. | Private. Used to include/exclude row on GUI table
Height = 'Height'
LW = 'LW'
Volume = 'Volume'
Position = 'Position'
Delta = '\u0394'
Shift = 'Shift'
Score = 'Score'
FigureOfMerit = 'FigureOfMerit'
Count = 'Count'
Colour = 'Colour'
Displacement = 'Displacement'
MatchScore = 'MatchScore'
DisplacementScore = Displacement+_+Score
Hash = '#'
SortingIndex = 'SortedIndex'
Binding = 'Binding'
Matching = 'Matching'
Matches = 'Matches'
Relative_ = 'Relative'
Comment = 'Comment'
Similarity = 'Similarity'
Error = 'Error'
Flag = 'Flag'
Label = 'Label'
FlagLabel = Flag+_+Label
SN = 'S/N'
Ratio = 'Ratio'
SubstanceSplitter = _
## References
Reference_PeakPosition = Reference_+Peak+Position         # -> Float | position of the reference peak
Reference_SubstanceName = Reference_ + Substance_+Name     # -> str   | substance Name linked to the reference spectrum
Reference_SubstancePid = Reference_ + Substance_+Pid       # -> str   | substance Pid linked to the reference spectrum

Reference_PeakHeight = Reference_+Peak+Height             # -> Float | Height of the reference peak
Reference_PeakVolume = Reference_+Peak+Volume             # -> Float | Volume of the reference peak
Reference_PeakLw = Reference_+Peak+LW                     # -> Float | Lw of the reference peak
Reference_PeakSNR = Reference_+Peak+SNR                   # -> Float | SNR of the reference peak
Reference_SNR = Reference_+SNR                            # -> Float | SNR of the reference spectrum
Reference_PeakPid = Reference_ +Peak+Pid                  # -> Str   | peak pid for the reference Peak
Reference_Pid = Reference_ + Pid                          # -> Str   |
Reference_PeakListPid = Reference_+PeakList+Pid           # -> Str   | peakList pid used for the reference spectrum. Used to group the dataframe
Reference_Colour = Reference_ + Colour                    # -> Str   |
Reference_SgPid = Reference_ + SpectrumGroup_ + Pid

## Reference More properties
Reference_Name = Reference_ + Name                        # -> Str   | name of the reference spectrum
Reference_Level = Reference_+'Level'                      # -> Int   | the hit level based on  how many experiment type the reference has appeared to be a hit.
Reference_MatchedStatus = Reference_+'MatchedStatus'      # -> Float | percentage of matched peaks
Reference_PeakDeltaShift = Reference_ + Peak + 'DeltaShift'            # -> Float | deltas in positions between the reference peak and the control/target peak
Reference_PeakAbsDeltaShift = Reference_ + Peak + 'Abs_DeltaShift'     # -> Float | abs deltas in positions
Reference_PeakMatchScore = Reference_+Peak+MatchScore   # -> Float | single peak matching score between the reference peak and the control/target peak
Reference_PeakMatchError = Reference_+Peak+Matching+Error
Reference_Score = Reference_ + Score                    # -> Float | total peak merit, derived from the screening calculation method, e.g. %change in peak Intensity, Volume or LW between the control/target peak
Reference_DisplacementScore = Reference_ + Displacement + Score                  # -> Float | total Displacement peak merit, derived from the screening calculation method, e.g. %change in peak Intensity, Volume or LW between the control/target peak
Reference_MatchingError =  Reference_+Matching+Error   # -> Float | high score, bad matching. 0 perfect match of multiple peaks.
Reference_MatchScore = Reference_+MatchScore            # -> Float | total peak matching score between the reference peak and the control/target peak
Reference_Similarity = Reference_+'LineShapeSimilaritiy'  # -> Float | similarity score based on the lineshape calculation mode between the reference peak and the control/target peak
Reference_ShiftedOverTolerance = Reference_+'ShiftedOverTolerance'   # -> Bool  | when the matched (reference-control/target) peak has shifted over a given tolerance
Reference_isConfirmed = Reference_ +'isConfirmed'         # -> Bool  | if the reference spectrum is a confirmed match
Reference_PeakIsConfirmed = Reference_ +Peak+'isConfirmed'# -> Bool  | if the reference peak is a confirmed match
Reference_Relative_SNR = Reference_+Relative_+SNR         # -> Float | Relative (eg mean,min,std) s/n derived from matched spectra (Target, control etc)
Reference_Comment = Reference_+Comment                    # -> str   | free text
Reference_Flag_Colour = Reference_+Flag+Colour            # -> str   | Hex definition of the flag
Reference_Flag_Label = Reference_+Flag+Label              # -> str   | Flag text

## Target
Target_PeakPosition = Target_+Peak+Position               # -> Float | position of the target peak
Target_PeakHeight = Target_+Peak+Height                   # -> Float | Height of the target peak
Target_PeakVolume = Target_+Peak+Volume                   # -> Float | Volume of the target peak
Target_PeakLw = Target_+Peak+LW                           # -> Float | Lw of the target peak
Target_PeakSNR = Target_ + Peak + SNR                     # -> Float | SNR of the target peak
Target_PeakPid = Target_+Peak+Pid                         # -> Str   | peak pid for the target spectrum peak which has been matched to the reference Peak
Target_Pid = Target_+Pid                                  # -> Str   | pid for the target spectrum where a peak has been matched to the reference Peak
Target_PeakListPid = Target_+PeakList+Pid                 # -> Str   | peakList pid used for the target spectrum. Used to group the dataframe
Target_Colour = Target_ + Colour
Target_PeakClosestCount = Target_+Peak+'ClosestCount'
Target_SgPid = Target_ + SpectrumGroup_ + Pid

## Control
Control_PeakPosition = Control_+Peak+Position             # -> Float | position of the control peak
Control_PeakHeight = Control_+Peak+Height                 # -> Float | Height of the control peak
Control_PeakVolume = Control_+Peak+Volume                 # -> Float | Volume of the control peak
Control_PeakLw = Control_+Peak+LW                         # -> Float | Lw of the control peak
Control_PeakSNR = Control_+Peak+SNR                       # -> Float | SNR of the control peak
Control_PeakPid = Control_+Peak+Pid                       # -> Str   | peak pid for the control spectrum peak which has been matched to the reference Peak
Control_Pid = Control_+Pid                                # -> Str   | pid for the control spectrum  which has been matched to the reference Peak
Control_PeakListPid = Control_+PeakList+Pid
Control_Colour = Control_ + Colour
Control_SgPid = Control_ + SpectrumGroup_ + Pid
Control_Relative_SNR = Control_+Relative_+SNR            # -> Float | Relative (eg mean,min,std) s/n derived from matched control spectra only
Control_PeakFoM = Control_+Peak+FigureOfMerit            # -> Float | control Peak Figure of merit

## Displacer_
Displacer_PeakPosition = Displacer_+Peak+Position             # -> Float | position of the displacer peak
Displacer_PeakHeight = Displacer_+Peak+Height                 # -> Float | Height of the displacer peak
Displacer_PeakVolume = Displacer_+Peak+Volume                 # -> Float | Volume of the displacer peak
Displacer_PeakLw = Displacer_+Peak+LW                         # -> Float | Lw of the displacer peak
Displacer_PeakSNR = Displacer_+Peak+SNR                       # -> Float | SNR of the displacer peak
Displacer_PeakPid = Displacer_+Peak+Pid                       # -> Str   | peak pid for the displacer spectrum peak which has been matched to the reference Peak
Displacer_Pid = Displacer_+Pid                                # -> Str   | pid for the displacer spectrum  which has been matched to the reference Peak
Displacer_PeakListPid = Displacer_+PeakList+Pid
Displacer_Colour = Displacer_ + Colour
Displacer_SgPid = Displacer_ + SpectrumGroup_ + Pid

## SpectrumHit
SpectrumHit_Name = SpectrumHit_+Name                      # -> Str   | usually the target spectrum is considered the SpectrumHit
SpectrumHit_PeakScore = SpectrumHit_+Peak+Score           # -> Float | control/target peak delta change
SpectrumHit_PeakDeltaShift = SpectrumHit_+Peak+'DeltaShift'       # -> Float | deltas in positions between the reference peak and the control/target peak
SpectrumHit_PeakAbsDeltaShift = SpectrumHit_+Peak+'Abs_DeltaShift'# -> Float | abs deltas in positions
SpectrumHit_Score = SpectrumHit_ +Score                   # -> Float | total control/target  delta change
SpectrumHit_MatchedStatus = SpectrumHit_+'MatchedStatus'  # -> Float | percentage of matched peaks
SpectrumHit_MatchScore = SpectrumHit_+MatchScore        # -> Float | total Match Score derived from single peaks
SpectrumHit_MatchError = SpectrumHit_+Matching+Error        # -> Float | total Match Error derived from single peaks

SpectrumHit_PeakDisplacementScore = SpectrumHit_+Displacement+Peak+Score   # -> Float | control/target/displacement peak score
SpectrumHit_DisplacementScore = SpectrumHit_ +Displacement+Score                   # -> Float | total control/target  delta change
Spectral_Similarity = f'Spectral_{Similarity}'          # -> Float | 0-1 | lineshape similarity  between control/target spectra. Score 1: identical spectra, Score 0: no similarity
SpectrumHit_comment = SpectrumHit_+Comment                # -> str   | free text, A single match (spectrumHit) comment.
Substance_Count = Substance_+Count                          # -> int. total number of substances present in the sample
Annotation = ' annotation'
## others
Sample_Name = Sample_+Name                                # -> Str   |
ExperimentType_Name = ExperimentType_+Name                # -> Str   |
DFReferenceCache = 'DFReferenceCache'
_ParentTable = 'ParentTable'
V0=  'V0'
V1 = 'V1'
V2 = 'V2'
V3 = 'V3'
EquationVariablesColumnShortcuts = {
                                    Reference : [V0,'R',],
                                    Target    : [V1,'T', ],
                                    Control   : [V2,'C', ],
                                    Displacer : [V3,'D', ],
                                    }
SuffixPeakProperties = [Position, Height, Volume, LW, SNR]
CommonPrefixes = [Reference_, Control_, Target_, Displacer_]
SGsPrefixes = [Reference_SgPid, Control_SgPid, Target_SgPid, Displacer_SgPid]
PeakPropertiesOnChange = [Pid, Position, Height, Volume, LW, SNR]

F = '19F'
H = '1H'

MatchTrainingSet4Exp = [F, H]

######## Used in GUI TABLES ##########

_RefPeakPosition = '%s %s \n%s' %(Peak, Position, Reference)
_ControlPeakPosition = '%s %s \n%s' %(Peak, Position, Control)
_ControlPeakHeight = '%s %s \n%s' %(Peak, Height, Control)
_ControlPeakLW = '%s %s \n%s' %(Peak, LW, Control)
_ControlPeakVolume = '%s %s \n%s' %(Peak, Volume, Control)

_TargetPeakPosition = '%s %s \n%s' %(Peak, Position, Target)
_TargetPeakHeight = '%s %s \n%s' %(Peak, Height, Target)
_TargetPeakLW = '%s %s \n%s' %(Peak, LW, Target)
_TargetPeakVolume = '%s %s \n%s' %(Peak, Volume, Target)

_DisplacerPeakPosition = '%s %s \n%s' %(Peak, Position, Displacer)
_DisplacerPeakHeight = '%s %s \n%s' %(Peak, Height, Displacer)
_DisplacerPeakLW = '%s %s \n%s' %(Peak, LW, Displacer)
_DisplacerPeakVolume = '%s %s \n%s' %(Peak, Volume, Displacer)

_BS = '%s %s' % (Binding, Score)
_DS = '%s %s' % (Displacement, Score)
_MS = '%s %s' % (Matching, Score)

_PBS = '%s \n%s %s' % (Peak, Binding, Score)
_PDS = '%s \n%s %s' % (Peak, Displacement, Score)
_PMS = '%s \n%s %s' % (Peak, Matching, Score)
_PME = '%s \n%s %s' % (Peak, Matching, Error)
_PML = '%s %s'      % (Peak, Label)

_SaSS = '%s \n%s %s' % (Sample, Similarity, Score)
_SaBS = '%s \n%s %s' % (Sample, Binding, Score)
_SaDS = '%s \n%s %s' % (Sample, Displacement, Score)
_SaMS = '%s \n%s %s' % (Sample, Matching, Score)
_SaME = '%s \n%s %s' % (Sample, Matching, Error)
_SaSC = '%s \n%s'      % (Substance, Count)

_SuBS = '%s \n%s %s' % (Substance, Binding, Score)
_SuDS = '%s \n%s %s' % (Substance, Displacement, Score)
_SuMS = '%s \n%s %s' % (Substance, Matching, Score)
_SuME = '%s \n%s %s' % (Substance, Matching, Error)

_RefSpectColour =  '%s \n%s' % (Reference, Colour)
_RTDeltaShift = 'Ref-Targ \n%s %s' %(Delta, Shift)
_CTDeltaShift = 'Cont-Targ \n%s %s' %(Delta, Shift)
_AbsRTDeltaShift = 'Ref-Targ \n|%s| %s' %(Delta, Shift)
_AbsCTDeltaShift = 'Cont-Targ \n|%s| %s' %(Delta, Shift)

_SuName = '%s \n%s'%(Substance, Name)
_SaName = '%s \n%s'%(Sample, Name)
_TaName = '%s \n%s'%(Target, Name)

_SuLabel = '%s \n%s'%(Substance, Label)
_RelSNR = '%s \n%s %s'%(Relative_, SN, Ratio)
_CtrSNR = '%s \n%s %s'%(Control, SN, Ratio)
_SCORE_FORM = '%0.3f'

_sstt = 'Line-shape similarity between Control-Target spectra. 0-1; Higher value -> higher similarity'
_ttSaSC = 'Total count of Substances per sample. Filtered by active filters.'
_pbstt = 'The peak binding score'
_rsTT = 'Cumulative score calculated from Peak Binding scores'
_sdstt = 'Cumulative score calculated from Peak Displacement scores'
_cmstt = 'Cumulative score calculated from Peak Matching scores'
_fitt = 'Flag identifier for the substance. E.g.: Hit, Non-Hit etc.'
######### used in graph and filters ####

_PBS_ = '%s %s %s' % (Peak, Binding, Score)
_PDS_ = '%s %s %s' % (Peak, Displacement, Score)
_PMS_ = '%s %s %s' % (Peak, Matching, Score)

_SaSS_ = '%s %s %s' % (Sample, Similarity, Score)
_SaBS_ = '%s %s %s' % (Sample, Binding, Score)
_SaDS_ = '%s %s %s' % (Sample, Displacement, Score)
_SaMS_ = '%s %s %s' % (Sample, Matching, Score)

_SuBS_ = '%s %s %s' % (Substance, Binding, Score)
_SuDS_ = '%s %s %s' % (Substance, Displacement, Score)
_SuMS_ = '%s %s %s' % (Substance, Matching, Score)
_SuME_ = '%s %s %s' % (Substance, Matching, Error)

_RelSNR_ = '%s %s %s'%(Relative_, SN, Ratio)
_Sa_comment = '%s \n%s'%(Sample, Comment)                   # -> str   | free text, Sum of all substances comments.
_Su_comment = '%s \n%s'%(Substance, Comment)                # -> str   | free text, Sum of all single match comments.

######## Hit Labelling ########

NONHIT = 'NonHit'
HIT = 'Hit'
COMPETITIVE = 'CompetitiveHit'
NONCOMPETITIVE = 'NonCompetitiveHit'
INCONCLUSIVE = 'Inconclusive'
INCONCLUSIVECOMPETITIVE = 'InconclusiveCompetitiveHit'
UNMATCHED = 'Unmatched'
EXCLUDED = 'Excluded'
REMOVEFLAG = '< Remove Flag >'


####### used in Hit Analyis module settings
Other = 'Other'

Min = 'min'
Max = 'max'
STD = 'std'
Mean = 'mean'
Sum = 'sum'
CalcOptions = ['min', 'max', 'std', 'mean', 'sum']
CalcMatchingOptions = ['min', 'max', 'mean']
CalcSNROptions = ['min', 'max', 'mean', 'std','median']

AddPlaceholders = 'AddPlaceholders'

# hitAnalysis base class watchable variable
CalculationMode = 'calculationMode'
CalculationEngine = 'calculationEngine'
DisplacementEngine = 'displacementEngine'
UseControlAsFirstArg = 'invertControlTarget'
TotalScoreEngine = 'totalScoreEngine'
TotalMatchingScoreEngine = 'totalMatchingScoreEngine'
ScaleDeltaScore = 'scaleDeltaScore'
RelativeSNRatioEngine = 'relativeSNRatioEngine'

######## Hit Conditional formating  ########

HitFlags = {
            HIT                         : '#008000', ## green
            NONHIT                      : '#FF0000', ## red
            COMPETITIVE                 : '#0000FF', ## blue
            NONCOMPETITIVE              : '#ADD8E6', ## lightblue
            INCONCLUSIVE                : '#FFA500', ## orange
            INCONCLUSIVECOMPETITIVE     : '#FF00FF', ## magenta
            EXCLUDED                    : '#807C7C', ## gray
            Other                       : '#000000', ## black
           }

HitFlagKeys = {
            HIT                         : 'H', # key modifier + key
            NONHIT                      : 'N',
            COMPETITIVE                 : 'C',
            NONCOMPETITIVE              : 'X',
            INCONCLUSIVE                : 'I',
            INCONCLUSIVECOMPETITIVE     : 'V',
            EXCLUDED                    : 'E',
            Other                       : 'O',
            REMOVEFLAG                  : 'R',
           }

ReversedHitFlagKeys = {v:k for k,v in HitFlagKeys.items()}


ConditionSymbolsDict = {
                        '>':    'Greater than',
                        '>=':   'Greater than or equal to',
                        '<':    'Less than',
                        '<=':   'Less than or equal to',
                        }

StrConditionSymbolsDict = {
                        '==':   'Equal',
                        '!=':   'Not equal to'
                        }

RevStrCondSymDict = {v:k for k,v in StrConditionSymbolsDict.items()}
AllConditionsDict = dict(ConditionSymbolsDict, **StrConditionSymbolsDict)

PredefinedComments = ['',
                      'Confidence: High',
                      'Confidence: Low',
                      'Confidence: Medium',
                      'Confirmed',
                      'Dubious reference annotation',
                      'False-Negative',
                      'False-Positive',
                      'Follow-up',
                      'Impurities',
                      'Inspect matching',
                      'Interesting event',
                      'Large shift effect',
                      'Large broadening effect',
                      'Not-Interesting event',
                      'Revisit',
                      'UnConfirmed']
# PredefinedComments.sort()
# print(PredefinedComments)
