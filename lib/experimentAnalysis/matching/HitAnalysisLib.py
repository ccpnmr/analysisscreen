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
__dateModified__ = "$dateModified: 2024-12-18 12:04:04 +0000 (Wed, December 18, 2024) $"
__version__ = "$Revision: 3.2.11 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2020-05-15 09:30:25 +0000 (Fri, May 15, 2020) $"
#=========================================================================================
# Start of code
#=========================================================================================
import math
import os
import uuid
import collections
import decorator
import pandas as pd
import random
import datetime
import numpy as np
from tqdm import tqdm
from os import path
from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingAlgorithms import match1Dpeaks, NearestMatch
from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingDataFrames import SubstanceMatches1D, SamplesMatches1D, \
    PeakMatches1D
from ccpn.core.lib.PeakPickers.PeakSnapping1D import _SnapFlag
from ccpn.util.Path import aPath
from functools import reduce
from ccpn.util.Logging import getLogger
from ccpn.framework.Application import getApplication, getProject
import ccpn.AnalysisScreen.lib.experimentAnalysis.PeakAnalysis as pa
from ccpn.AnalysisScreen.lib.experimentAnalysis.Common import _normaliseArray, _weightedScore
from ccpn.AnalysisScreen.lib.experimentAnalysis.matching import trainingSets, MatchingVariables as mv
from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.Classifier import MatchingClassifier, \
    DefaultClassifiersInputs, DecisionTreeClassifier
from ccpn.core.Substance import _getSubstanceByName
from ccpn.AnalysisScreen.lib.experimentAnalysis.Common import SubstanceNames
from collections import defaultdict
from ccpn.core.lib.PeakPickers.PeakSnapping1D import _getBins

def _setDataFrameType(cls):
    """
    used to change the type of a DataFrame to a custom Object when dealing
    with pandas operations that can result in a reversing of the type (to the original DataFrame type)
    """
    @decorator.decorator
    def theDecorator(*args, **kwargs):
        func = args[0]
        args = args[1:]
        if args and isinstance(args[0], pd.DataFrame):
            args[0].__class__ = cls
        result = func(*args, **kwargs)
        return result
    return theDecorator


def updatePeakOnChange(df, index, peakPid, project, columnPrefix):
    df = df.set_index(df[mv._ID], drop=False)
    peak = project.getByPid(peakPid)
    if peak:
        dd = {mv.Pid: peak.pid, mv.Position: peak.position[0], mv.Height: peak.height,
              mv.Volume: peak.volume, mv.LW: peak.lineWidths[0], mv.SNR: peak.signalToNoiseRatio}
        for suffix, value in dd.items():
            df.loc[index, columnPrefix + mv.Peak + suffix] = value
    return df

def _getSubstanceFromPeak(peak):
    if peak.annotation is not None:
        return  _getSubstanceByName(peak.project, name=peak.annotation)
    else:
        return _fetchSubstanceFromReferenceSpectrum(peak.peakList.spectrum)

@_setDataFrameType(PeakMatches1D)
def replacePeak(df, index, newPeakPid, project, columnPrefix):
    """
    :param df: the main dataFrame
    :param index: the _ID value. unique identifier for the row
    :param newPeakPid: pid if None, will just remove the information.
    :param project: project object
    :param columnPrefix: the column prefix for the relative peak to replace. E.g. given in
                        Reference_ will wipe all info relative to the reference peak...
    :return: amended dataFrame. NB: scores are not automatically recalculated. Use rebuild functions.
    """
    columns = df._getColumnsByPrefix(columnPrefix)
    df = df.set_index(df[mv._ID], drop=False)
    df.loc[index, columns] = [None]*len(columns) # clean all info for columns containing the prefix
    if project:
        peak = project.getByPid(newPeakPid)
        if peak:
            peakDD = {mv.Pid   : peak.pid, mv.Position: peak.position[0], mv.Height: peak.height,
                      mv.Volume: peak.volume, mv.LW: peak.lineWidths[0], mv.SNR: peak.signalToNoiseRatio}
            spDD = {mv.Pid : peak.peakList.spectrum.pid, mv.Colour: peak.peakList.spectrum.sliceColour}
            # update peak properties
            for suffix, value in peakDD.items():
                df.loc[index, columnPrefix + mv.Peak + suffix] = value
            # update peak.spectrum properties
            for suffix, value in spDD.items():
                df.loc[index, columnPrefix + suffix] = value
            df.loc[index, columnPrefix+mv.PeakList+mv.Pid] = peak.peakList.pid
            # update Substance properties
            if columnPrefix == mv.Reference_:
                substance = _getSubstanceFromPeak(peak)
                if substance:
                    df.loc[index, mv.Reference_SubstancePid] = substance.pid
                    df.loc[index, mv.Reference_SubstanceName] = substance.name
    return df

def setReferenceSubstanceConfirmed(df, referenceSuPid, state):
    """
    :param df: the main dataFrame
    :param referenceSuPid: pid
    :param state: Bool
    :return: amended dataFrame.
    """
    df.set_index(df[mv._ID], inplace=True, drop=False)
    dfRef = _getDFforReference(df, referenceSuPid, mv.Reference_SubstancePid)
    indexes = dfRef[mv._ID]
    df.loc[indexes, mv.Reference_PeakIsConfirmed] = [state]*len(indexes)
    return df

def setMatchesComment(df, indexes, comment):
    """
    :param df: the main dataFrame
    :param id: str
    :param comment: str
    :return: amended dataFrame.
    """
    df.loc[indexes, mv.Reference_Comment] = [comment]*len(indexes)
    return df

def setReferenceFlagLabel(df, pid, flagLabel):
    """
    :param df: the main dataFrame
    :param pid: pid
    :param flagLabel: str one of the key predefined in mv.HitFlags
    :return: amended dataFrame.
    """

    flagColour = mv.HitFlags.get(flagLabel)
    df.set_index(df[mv._ID], inplace=True, drop=False)
    dfRef = _getDFforReference(df, pid, mv.Reference_SubstancePid)
    indexes = dfRef[mv._ID]
    df.loc[indexes, mv.Reference_Flag_Label] = [flagLabel]*len(indexes)
    df.loc[indexes, mv.Reference_Flag_Colour] = [flagColour] * len(indexes)
    # df.loc[indexes, mv.EXCLUDED] = [False] * len(indexes) #not in used/confusing
    return df

def setExcludedFromCalculation(df, pid, excluded=True, figureOfMerit=0):
    """
    :param df: the main dataFrame
    :param pid: pid
    :param excluded: bool
    :return: amended dataFrame.
    """
    df.set_index(df[mv._ID], inplace=True, drop=False)
    dfRef = _getDFforReference(df, pid, mv.Reference_SubstancePid)
    indexes = dfRef[mv._ID]
    if excluded:
        flagColour = mv.HitFlags.get(mv.EXCLUDED)
        df.loc[indexes, mv.Reference_Flag_Label] = [mv.EXCLUDED]*len(indexes)
        df.loc[indexes, mv.Reference_Flag_Colour] = [flagColour] * len(indexes)

    else:
        # remove the excluded flag
        df.loc[indexes, mv.Reference_Flag_Label] = [None] * len(indexes)
        df.loc[indexes, mv.Reference_Flag_Colour] = [None] * len(indexes)

    return df

def _setFlagLabelToReferences(df, referencesPids, flagLabel):
    for referencePid in referencesPids:
        df = setReferenceFlagLabel(df, referencePid, flagLabel)
    return df

def _isNaN(value):
    if not value:
        return True
    if isinstance(value, str):
        return False
    if math.isnan(value):
        return True
    if pd.isna(value):
        return True
    if np.isnan(value):
        return True

def _setCommentToReferences(df, ids, comment):

    df = setMatchesComment(df, ids, comment)
    return df

def _setExcludedLabelToReferences(df, referencesPids, excluded=True, figureOfMerit=0):
    for referencePid in referencesPids:
        df = setExcludedFromCalculation(df, referencePid, excluded=excluded, figureOfMerit=figureOfMerit)
    return df

def getIndexesFromPid(df, pid):
    """
    get indeces of the selected pid
    :return: masked df
    """
    indeces = df[df.isin([pid])].stack(0).reset_index()[mv._ID].values
    return indeces

@_setDataFrameType(PeakMatches1D)
def getRowsFromPids(df, refPeakPid=None, targetPeakPid=None, controlPeakPid=None):
    """
    get a masked df where just the selected pids are present
    :return: masked df
    """

    df.set_index(df[mv._ID], inplace=True, drop=False)
    masks = []
    for header, value in zip([mv.Reference_PeakPid, mv.Target_PeakPid, mv.Control_PeakPid ],
                             [refPeakPid, targetPeakPid, controlPeakPid]):
        if value is not None:
            masks.append(df[header] == value)
    masks = []
    for header, value in zip([mv.Reference_PeakPid, mv.Target_PeakPid, mv.Control_PeakPid],
                             [refPeakPid, targetPeakPid, controlPeakPid]):
        if value is not None:
            masks.append([header, value])
    if len(masks)==0: return PeakMatches1D()
    masked = [(df[masks[i][0]] == masks[i][1]) for i in range(len(masks))]
    mask = reduce(np.logical_and, masked)
    # indices = df.index[mask].tolist()
    maskedRows = df[mask]
    return maskedRows

def recalculateDeltaShiftScores(df):
    """
    :param df: the main df PeakMatches1D
    :return: amended df
    """
    # TODO replace with .loc[row,col] = value
    df.set_index(df[mv._ID], inplace=True, drop=False)
    df[mv.Reference_PeakDeltaShift] = (df[mv.Reference_PeakPosition].astype(float) - df[mv.Target_PeakPosition].astype(float)).round(3)
    df[mv.Reference_PeakAbsDeltaShift] = ((df[mv.Reference_PeakPosition].astype(float) - df[mv.Target_PeakPosition].astype(float)).round(3)).abs()
    df[mv.SpectrumHit_PeakDeltaShift] = (df[mv.Control_PeakPosition].astype(float) - df[mv.Target_PeakPosition].astype(float)).round(3)
    df[mv.SpectrumHit_PeakAbsDeltaShift] = ((df[mv.Control_PeakPosition].astype(float) - df[mv.Target_PeakPosition].astype(float)).round(3)).abs()
    return df


def buildSubstancesDataFrame(df, referenceSubstancePids,
                             referenceDeltaScoreCalcMode='sum',
                             referenceMatchingScoreCalcMode='mean',
                             referenceRelativeSNRCalcMode='mean',
                             scaleDeltaScores=False):
    """

    :param df: PeakMaches1D. main df containing all the info from an automated calculation
    :param referenceSubstancePids: list of Substance Pid linked to reference spectrum used in the screening calculation
    :param referenceDeltaScoreCalcMode: method to use for calculating the total score for a reference based on single
                                        matched peaks to the control/target signalChange score
    :param scaleDeltaScores: rescale to have values 0-1
    :return:
    """
    df.__class__ = PeakMatches1D
    _mainDict = defaultdict(list)
    # _args = [df, referenceDeltaScoreCalcMode, referenceMatchingScoreCalcMode, referenceRelativeSNRCalcMode]
    # dictList = list(map(lambda suPid: _getReferenceDataDict(suPid, *_args), referenceSubstancePids))
    # mainDict = list(map(lambda dd: mergeDefaultDicts(_mainDict, dd), dictList))[-1]

    mainDict = defaultdict(list)
    for referenceSubstancePid in referenceSubstancePids:
        dd = _getReferenceDataDict(referenceSubstancePid, df, referenceDeltaScoreCalcMode,  referenceMatchingScoreCalcMode, referenceRelativeSNRCalcMode)
        mainDict = mergeDefaultDicts(mainDict, dd)

    referenceMatches1D = pd.DataFrame(mainDict)
    referenceMatches1D.__class__ = SubstanceMatches1D
    if referenceMatches1D.empty:
        return referenceMatches1D

    if scaleDeltaScores:
        referenceMatches1D[mv.Reference_Score] = _normaliseArray(referenceMatches1D[mv.Reference_Score].values)
    referenceMatches1D[mv.Serial] = np.arange(1, len(referenceSubstancePids) + 1)

    ## replace scores with Nan if substanceFlag is Excluded
    scoreHeaders = [mv.Reference_Score, mv.Reference_DisplacementScore ]
    referenceMatches1D = _setExcludedScores(referenceMatches1D,  excludingHeaders=scoreHeaders, conditionFlag=mv.EXCLUDED, replacingWith=np.nan)
    referenceMatches1D.set_index(mv.Reference_SubstancePid, inplace=True, drop=False)

    return referenceMatches1D

def buildSamplesDataFrame(df, targetSpectraPids, totScoreCalc, referenceMatchingScoreCalcMode, scaleDeltaScores=False, project=None):
    """
    create a dataframe filtered by the sample property from the main PeakMatches1D
    """
    df.__class__ = PeakMatches1D
    mainDict = defaultdict(list)
    for spPid in targetSpectraPids:
        spDf = _getDFforSpectrumPid(df, spPid, mv.Target_Pid)
        dd = _getUpdatedSampleDict(targetSpectrumPid=spPid,
                                spectrumDf=spDf,
                                totScoreCalc=totScoreCalc,
                                referenceMatchingScoreCalcMode=referenceMatchingScoreCalcMode,
                                project=project)
        mainDict = mergeDefaultDicts(mainDict, dd)
    sampleMatches1D = pd.DataFrame(mainDict)
    sampleMatches1D.__class__ = SamplesMatches1D
    if not sampleMatches1D.empty:
        sampleMatches1D.set_index(mv.Target_Pid, inplace=True, drop=False)

    if scaleDeltaScores:
        sampleMatches1D[mv.SpectrumHit_Score] = _normaliseArray(sampleMatches1D[mv.SpectrumHit_Score].values)
        # sampleMatches1D[mv.SpectrumHit_DisplacementScore] = _normaliseArray(sampleMatches1D[mv.SpectrumHit_DisplacementScore].values)

    sampleMatches1D[mv.Serial] = np.arange(1, len(targetSpectraPids)+1)
    return sampleMatches1D

def reCalculateSignalChangeScores(df, func, resultHeader, variables):
    """
    Recalculates the single peak signalChange score based on the column values in header1 and header2.
    :param df:
    :param func: callable. Valid functions are defined in ccpn.AnalysisScreen.lib.experimentAnalysis.PeakAnalysis
    :param v1: str. column header present in the PeakMatches df
    :param v2: str. same as header1
    :return: the amended df
    """
    df = _applyFuncToDf(df, func, resultHeader, variables)
    return df

def reCalculateSignalChangeScoresFromEval(df, text, resultHeader, headers):
    """
    Recalculates the single peak signalChange score based on the column values in v1 and v2 and an eval text.
    :param df:
    :param header1: str. column header present in the PeakMatches df. e.g Target_PeakHeight
    :param header2: str. same as v1
    :param text: a string containing an Equation in the Python syntax
    :return: the amended df
    """
    # TobeReimplemented as more generic and flexible.
    allowedVariables = ['V1', 'V2', 'V3'] # Target, control, displacer
    if text:
        try:
            if len(headers) == len(allowedVariables):
                r = (list(zip(allowedVariables, headers)))
                for i in r:
                    text = text.replace(*i)
                if all([i in df.columns for i in headers]):
                    result = df.eval(text)
                    df[resultHeader] = result
        except Exception as err:
            df[resultHeader] = [np.NaN]*len(df[resultHeader])
            getLogger().warn('Function not understood: %s. Use a Python syntax with variables as'
                             ' V1, V2, V3 for the Target, Control and Displacer peak property. Error: %s' %(text, err))
    else:
        df[resultHeader] = [np.NaN] * len(df[resultHeader])
        getLogger().warn('Function text cannot be empty. Use a Python syntax and the variables as'
                         ' V1, V2, V3 for the Target, Control and Displacer peak property.')
    return df

def reCalculateScoresByMode(df, mode=mv.Height, funcName=pa.RelativeChange.MethodName, calculation=mv.CalculationEngine):
    """
    Recalculates the single peak signalChange score based on the peak property.
    :param df:
    :param mode: str. One of: mv.Height/LW/Volume
    :param funcName: func name as Defined in PeakAnalysis
    :return: the amended df
    """
    modes = {
            mv.Height: (mv.Target_PeakHeight, mv.Control_PeakHeight, mv.Displacer_PeakHeight),
            mv.LW: (mv.Target_PeakLw, mv.Control_PeakLw, mv.Displacer_PeakLw),
            mv.Volume: (mv.Target_PeakVolume, mv.Control_PeakVolume, mv.Displacer_PeakVolume)
            }
    resultHeaders = {
            mv.CalculationEngine : mv.SpectrumHit_PeakScore,
            mv.DisplacementEngine: mv.SpectrumHit_PeakDisplacementScore
            }
    funcs = {
            mv.CalculationEngine : pa.EngineNamesDict,
            mv.DisplacementEngine: pa.DisplacementEngineNamesDict
            }
    if mode not in modes:
        getLogger().warn('Mode not available. use one of: "%s". Used Height instead.' % ', '.join(list(modes.keys())))
        mode = mv.Height
    dictF = funcs.get(calculation)
    e = dictF.get(funcName)
    if e is not None:
        df = reCalculateSignalChangeScores(df=df, func=e.calculate,
                                           resultHeader=resultHeaders.get(calculation), variables=modes.get(mode))
    else:
        df = reCalculateSignalChangeScoresFromEval(df=df, text=funcName, resultHeader=resultHeaders.get(calculation),
                                                   headers=modes.get(mode))
    # don't include in calculation if flagged as excluded.
    df = _setExcludedScores(df, conditionFlag=mv.EXCLUDED, replacingWith=np.nan)
    return df

def _setExcludedScores(df, excludingHeaders=None, conditionFlag=mv.EXCLUDED, replacingWith=np.nan):
    """Replace with a value (e.g.Nan) in the excludingHeaders if a condition is met. Return the amended df."""
    if not isinstance(excludingHeaders, (list,tuple)):
        excludingHeaders = [mv.SpectrumHit_PeakScore, mv.SpectrumHit_PeakDisplacementScore]
    for excludedScore in excludingHeaders:
        df[excludedScore] = np.where(df[mv.Reference_Flag_Label] == conditionFlag, replacingWith, df[excludedScore])
    return df

def getDefaultTrainingMatchingClassifierFilePath(experimentTypeName='19F'):
    """
    :param experimentType: str. one of: 1H, 19F
    :return: a filePath for the xlsx file
    """
    trainingFilesPath = aPath(trainingSets.__file__)
    directory = str(trainingFilesPath.parent)
    availableFileNames = [i for i in os.listdir(directory) if i.startswith(experimentTypeName)]
    if len(availableFileNames)>0:
        findFirst = availableFileNames[0]
        testTrainingFile = path.join(directory, findFirst)
        return testTrainingFile
    else:
        return ''

def getDefaultMatchingConditionFilePath(experimentTypeName='19F', prefix='MatchingConditions'):
    """
    Find the matching Condition file
    :param experimentType: str. one of: 1H, 19F
    :return: a filePath for the xlsx file
    """
    filesPath = aPath(trainingSets.__file__)
    directory = str(filesPath.parent)
    availableFileNames = [i for i in os.listdir(directory) if prefix in i and experimentTypeName in i]
    if len(availableFileNames)>0:
        findFirst = availableFileNames[0]
        found = path.join(directory, findFirst)
        return found
    else:
        return ''

def _getMatchingConditionsData(experimentTypeName='19F', matchingConditionFilePath=None):
    file = matchingConditionFilePath or getDefaultMatchingConditionFilePath(experimentTypeName=experimentTypeName)
    if file is not None:
        df = pd.read_excel(file)
        return df

def _recalculateMatchingScoresData(project, matchingData, conditionData, intraLimits=[0.005], rawDataDict=None):
    from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.ConfidenceScoreDataBuilder import _calculateMatchingScoresFromConditionData
    data = _calculateMatchingScoresFromConditionData(project,
                                                     matchingData=matchingData,
                                                     conditionData = conditionData,
                                                     intraLimits=intraLimits,
                                                     rawDataDict=rawDataDict)

    return data

def calculateClosestTargetPeaks(df, limit):
    ndf = df.drop_duplicates(subset=mv.Target_PeakPid)
    df.set_index(df[mv._ID], inplace=True, drop=False)
    for i, v in ndf.iterrows():
        a = ndf[mv.Target_PeakPosition].values
        query  = v[mv.Target_PeakPosition]
        r = np.where((a >= abs(query) - limit) & (a <= abs(query) + limit))
        c = a[r]
        pid = v[mv.Target_PeakPid]
        if len(c) == 0 :
            count = None
        else:
            count = len(c)-1
        ixs = getIndexesFromPid(df, pid)
        pidOccur = df.isin([pid]).sum(axis=0)[mv.Target_PeakPid]
        if pidOccur is not None and count is not None:
            score = abs(pidOccur)#+abs(count)
        else:
            score = None
        df.loc[ixs, mv.Reference_PeakMatchScore] = score
    # refTargetShift = _normaliseArray(df[mv.Reference_PeakAbsDeltaShift])
    # contTargetShift = _normaliseArray(df[mv.SpectrumHit_PeakAbsDeltaShift])
    nScores = 1 - _normaliseArray(df[mv.Reference_PeakMatchScore])

    df.loc[:, mv.Reference_PeakMatchScore] = nScores
    return df

def _updateSampleDFfromMainDF(targetSpectrumPid, spectrumDf, sampleMatches1DRow, totScoreCalc='sum', referenceMatchingScoreCalcMode='mean', project=None):
    sampleMatches1DRow[mv.SpectrumHit_Score] = _applyTotScoreCalcMode(spectrumDf[mv.SpectrumHit_PeakScore],totScoreCalc)
    sampleMatches1DRow[mv.SpectrumHit_DisplacementScore] = _applyTotScoreCalcMode(spectrumDf[mv.SpectrumHit_PeakDisplacementScore],totScoreCalc)
    sampleMatches1DRow[mv.SpectrumHit_MatchScore] = _applyTotScoreCalcMode(spectrumDf[mv.Reference_PeakMatchScore],referenceMatchingScoreCalcMode)
    if mv.Reference_PeakMatchError in spectrumDf:
        sampleMatches1DRow[mv.SpectrumHit_MatchError] = _applyTotScoreCalcMode(spectrumDf[mv.Reference_PeakMatchError],
                                                                           referenceMatchingScoreCalcMode)
    sampleMatches1DRow[mv.Substance_Count] = _getSubstanceCountPerSample(spectrumDf, targetSpectrumPid)
    targetSpectrumName = targetSpectrumPid.split('SP:')[-1]
    sampleMatches1DRow[mv.SpectrumHit_Name] = targetSpectrumName
    controlPids = spectrumDf[mv.Control_Pid].dropna().unique()
    displacerPids = spectrumDf[mv.Displacer_Pid].dropna().unique()
    controlSpectrumPid = None
    if len(controlPids)>0:
        sampleMatches1DRow[mv.Control_Pid] = controlSpectrumPid = controlPids[0]
    if len(displacerPids)>0:
        sampleMatches1DRow[mv.Displacer_Pid] = displacerPids[0]
    if project is not None:

        targetSpectrum = project.getByPid(targetSpectrumPid)
        if targetSpectrum.sample:
            sampleMatches1DRow[mv.Sample_Name] = targetSpectrum.sample.name
        sampleMatches1DRow[mv.Spectral_Similarity] = spectrumDf[mv.Spectral_Similarity].values[-1]

def _getUpdatedSampleDict(targetSpectrumPid, spectrumDf, totScoreCalc='sum', referenceMatchingScoreCalcMode='mean', project=None):
    dd = defaultdict(list)
    spectrumHit_Score =  _applyTotScoreCalcMode(spectrumDf[mv.SpectrumHit_PeakScore],totScoreCalc)
    spectrumHit_DisplacementScore = _applyTotScoreCalcMode(spectrumDf[mv.SpectrumHit_PeakDisplacementScore],totScoreCalc)
    spectrumHit_MatchScore = _applyTotScoreCalcMode(spectrumDf[mv.Reference_PeakMatchScore],referenceMatchingScoreCalcMode)
    substance_Count = _getSubstanceCountPerSample(spectrumDf, targetSpectrumPid)
    targetSpectrumName = targetSpectrumPid.split('SP:')[-1]
    controlPids = spectrumDf[mv.Control_Pid].dropna().unique()
    displacerPids = spectrumDf[mv.Displacer_Pid].dropna().unique()
    spectral_Similarity = np.nan
    if mv.Spectral_Similarity in spectrumDf:
        spectral_Similarity = spectrumDf[mv.Spectral_Similarity].values[-1]

    dd[mv.Target_Pid].append(targetSpectrumPid)
    dd[mv.SpectrumHit_Score].append(spectrumHit_Score)
    dd[mv.SpectrumHit_DisplacementScore].append(spectrumHit_DisplacementScore)
    dd[mv.SpectrumHit_MatchScore].append(spectrumHit_MatchScore)
    dd[mv.Substance_Count].append(substance_Count)
    dd[mv.SpectrumHit_Name].append(targetSpectrumName)

    if len(controlPids)>0:
        dd[mv.Control_Pid].append(controlPids[0])
    if len(displacerPids)>0:
        dd[mv.Displacer_Pid].append(displacerPids[0])
    if project is not None:
        targetSpectrum = project.getByPid(targetSpectrumPid)
        if targetSpectrum.sample:
            dd[mv.Sample_Name].append(targetSpectrum.sample.name)
        dd[mv.Spectral_Similarity].append(spectral_Similarity)
    return dd

def _addPeakToPeakMatches1D(df, newPeakPid, project, columnPrefix):
    if isinstance(df, PeakMatches1D):
        if not _pidIsInDf(df, newPeakPid):
            emptyPeakMatches1D = PeakMatches1D()
            newRow = emptyPeakMatches1D[columnPrefix+mv.Peak+mv.Pid] = [newPeakPid]
            df = df.append(newRow, ignore_index=True)
            df.__class__ = PeakMatches1D
            df._applyID()
            df.set_index(df[mv._ID], inplace=True, drop=False)
            indexes = getIndexesFromPid(df, newPeakPid)
            if len(indexes)==1:
                index = indexes[0]
                df = replacePeak(df, index=index, newPeakPid=newPeakPid, project=project, columnPrefix=columnPrefix)
    return df

def _addUnmatchedPeaksToDFfromPeakListPid(df, peakListPid, project, columnPrefix):
    pl = project.getByPid(peakListPid)
    if pl is not None and not pl.isDeleted:
        for peak in pl.peaks:
            if peak is not None and not pl.isDeleted:
                df = _addPeakToPeakMatches1D(df, peak.pid, project, columnPrefix)
    return df

def _addNewPeaksToDF(df, peaks, spectrumGroups):
    """
    Creates new rows in the PeakMatches1D dataframe based on 1D position-sorted peaks.
    Peaks are added cyclically from the largest list an distributed based on their spectrumGroup.
    E.g. for 4 SpectrumGroups: Reference_; Control_; Target_; Displacer_ and the following 8 peaks:
    ==> 2-References(r1,r2); 2-Controls(c1,c2); 2-Targets(t1,t2); 2-Displacers(d1,d2), it will appear in DF as:
                ==============================================================
                # | ..Reference.. | ..Control.. | ..Target..  | ..Displacer..
                .....
                1 |  r1(7.0)      |  c1(7.1)    | t1(7.1)     | d1(7.1)
                2 |  r2(8.1)      |  c2(8.0)    | t2(8.0)     | d2(8.0)
                .....
                ==============================================================
    """
    from ccpn.util.Common import zipCycle

    peakMatches1D = df
    prefixes = mv.CommonPrefixes
    dd = {px: [] for px in prefixes}
    for peak in peaks:
        for sg, px in zip(spectrumGroups, prefixes):
            if sg in peak.peakList.spectrum.spectrumGroups:
                dd.get(px).append(peak)
    for pp in zipCycle(*[sorted(s, key=lambda x: x.position[0], reverse=True) for s in dd.values()]):
        pdRow = peakMatches1D.getRowTemplate()
        _id = _getUniqueID()
        targetSpectrum = None
        for thePeak, prefix in zip(pp, prefixes):
            if thePeak:
                _fillCommonPeakProperies(pdRow, prefix=prefix, peak=thePeak)
                if not targetSpectrum:
                    if prefix == mv.Target_:
                        targetSpectrum = thePeak.spectrum
        # add rest of sample informations
        if targetSpectrum.sample:
            pdRow[mv.Sample_Name] = targetSpectrum.sample.name
        pdRow[mv._ID] = _id
        peakMatches1D.loc[_id] = pdRow
    return df

def _pidIsInDf(df, pid):
    return len(getIndexesFromPid(df, pid)) > 0

def _getColumnPrefixesByPeakPid(df, peakPid):
    """
    :param df: the main df PeakMatches1D
    :param peakPid: str
    :return: str, prefix_ as mv.References_
    """

    columns = collections.OrderedDict([
                                      (mv.Reference_, mv.Reference_PeakPid),
                                      (mv.Target_, mv.Target_PeakPid),
                                      (mv.Control_, mv.Control_PeakPid),
                                      (mv.Displacer_, mv.Displacer_PeakPid)
                                      ])
    prefixes = []
    for prefix, columnName in columns.items():
        if peakPid in df[columnName].values:
            prefixes.append(prefix)
    return list(set(prefixes))

def _updatePeakOnDF(df, peakPid, project, deletePeak=False, recalculateDeltaShifts=True):
    indexes = getIndexesFromPid(df, peakPid)
    columnPrefixes = _getColumnPrefixesByPeakPid(df, peakPid)
    for columnPrefix in columnPrefixes:
        for index in indexes:
            if deletePeak:
                peakPid = None
            df = updatePeakOnChange(df, index, peakPid, project, columnPrefix)
    if recalculateDeltaShifts:
        df = recalculateDeltaShiftScores(df)
    return df

# from ccpn.core.lib.Cache import cached
# @cached('DFforReference', maxItems=2000, debug=False)
def _getDFforReference(df, pid, pidHeader=mv.Reference_Pid ):
    """
    :param pid: str
    :return: a dataframe containing info relative to a reference from the main df (containing all screening data)
    """
    return df[df[pidHeader] == pid]

def _getDFforValues(df, values, headerName):
    return df[df[headerName].isin(values)]

def getDFforSubstancePids(df, pids):
    """
    :param pids: lists of str
    :return: a dataframe containing info relative to a reference from the main df (containing all screening data)
    """
    pids = [pid for pid in pids if pid is not None]
    return _getDFforValues(df, pids, mv.Reference_SubstancePid)

def _removeRowsByValues(df, values, headerName):
    """
    Remove all rows where values appears for the given headerName column
    """
    filterDf = _getDFforValues(df, values, headerName)
    df = df.drop(index=filterDf[mv._ID].values, errors='ignore')
    return df

def getDFforSubstanceNames(df, names):
    """
    :param names: lists of str
    :return: a dataframe containing info relative to a reference from the main df (containing all screening data)
    Warning.
    Multiple Substances can have the same name but different labelling (which makes a different pid). Use
    getDFforSubstancePids instead.
    """
    return _getDFforValues(df, names, mv.Reference_SubstanceName)

def getDFforSampleNames(df, names):
    """
    :param names: lists of str
    :return: a dataframe containing info relative to a sample from the main df
    """
    return _getDFforValues(df, names, mv.Sample_Name)


def newDSFromSubstancesPids(parentDataTable, df, pids, name=None, sgDict=None):
    """Called from HitAnalysis module when creating a subset """
    ii = getDFforSubstancePids(df, pids)
    project = parentDataTable.project
    dataTable = _newDTfromDF(ii, project, dsName=name, sgDict=sgDict)
    dataTable.setMetadata(mv._ParentTable, parentDataTable.pid)
    return dataTable

def _getDFforSpectrumPid(df, pid, columHeader):
    """
    :param pid: str
    :param columHeader: str
    :return: a dataframe where the pid is present in the selected columHeader
    """
    return df[df[columHeader] == pid]

def _applyTotScoreCalcMode(series, totScoreCalcMode='sum'):
    """

    :param series: series containing floats relative to a score.
    :param totScoreCalcMode: str. one of:  min, max, std, mean, sum
    :return: a float or None
    """
    if totScoreCalcMode in ['min', 'max', 'std', 'mean', 'sum', 'median']:
        func = getattr(series, totScoreCalcMode)
        if func is not None:
            return func()
    if totScoreCalcMode == 'weighted':
        return _weightedScore(series.values)

def _calculateRelativeSNR(series, columnsHeaders=None, calculationMode='min'):
    """
    Calculate the Signal To Noise ratio based on multiple spectra
    :param columnsHeaders: a list of input columnHeaders eg. [mv.Control_PeakSNR, mv.Displacer_PeakSNR]
    :param calculationMode: str. one of:  min, max, std, mean.
    :return: float
    """
    if columnsHeaders is None:
        columnsHeaders = [mv.Control_PeakSNR]
    col = series.loc[:, columnsHeaders]
    if calculationMode in ['min', 'max', 'std', 'mean', 'median']:
        func = getattr(col, calculationMode)
        result = func(axis=1)
        if len(result.values)>0:
            return result.values[0]

def _getNameFromPid(aPidStr):
    """
    get the  name from pid without to be coupled to Project.
    Project must be decoupled, hence this function.
    In this situation  e.g. a dataframe can be handled without having the object or the project but only a str.
    :param aPidStr: a string
    :return: the string between ":" and first "."  excluded.
    """
    import re
    temp = re.sub(r'^.*?:',"", aPidStr) #removes anything before ":" (e.g.:  "SP:")
    name = re.sub(r'\..*',"", temp)     #removes anything after "." (e.g.: ".labelling")
    return name

def _updateReferenceDFfromMainDF(referenceSubstancePid, referenceDf, referenceMatches1DRow,
                                 referenceDeltaScoreCalcMode='sum',
                                 referenceMatchingScoreCalcMode='mean',
                                 referenceRelativeSNRCalcMode='mean'):
    substanceName = _getNameFromPid(referenceSubstancePid)
    referenceName = substanceName
    referenceMatches1DRow[mv.Reference_Name] = referenceName
    referenceMatches1DRow[mv.Reference_SubstanceName] = substanceName
    # apply calculation Functions
    referenceMatches1DRow[mv.Reference_Score] = _applyTotScoreCalcMode(referenceDf[mv.SpectrumHit_PeakScore], referenceDeltaScoreCalcMode)
    referenceMatches1DRow[mv.Reference_DisplacementScore] = _applyTotScoreCalcMode(referenceDf[mv.SpectrumHit_PeakDisplacementScore], referenceDeltaScoreCalcMode)
    referenceMatches1DRow[mv.Reference_MatchScore] = _applyTotScoreCalcMode(referenceDf[mv.Reference_PeakMatchScore], referenceMatchingScoreCalcMode)
    referenceMatches1DRow[mv.Reference_MatchingError] = _applyTotScoreCalcMode(referenceDf[mv.Reference_PeakMatchError], referenceMatchingScoreCalcMode)

    # referenceMatches1DRow[mv.Reference_Relative_SNR] = _calculateRelativeSNR(referenceDf, calculationMode=referenceRelativeSNRCalcMode)
    referenceMatches1DRow[mv.Control_Relative_SNR] = _calculateRelativeSNR(referenceDf, columnsHeaders=[mv.Control_PeakSNR], calculationMode=referenceRelativeSNRCalcMode)

    # add other properties
    headers = [mv.Reference_Comment, mv.Reference_Flag_Colour, mv.Reference_Flag_Label, mv.Control_Pid, mv.Target_Pid,
                mv.Displacer_Pid, mv.SpectrumHit_Name, mv.Sample_Name]
    for header in headers:
        if len(referenceDf[header].values) > 0:
            referenceMatches1DRow[header] = referenceDf[header].values[0]

def _tempRefBuild(referenceSubstancePid, df, referenceMatches1D, referenceDeltaScoreCalcMode,
                  referenceMatchingScoreCalcMode, referenceRelativeSNRCalcMode):
    referenceDf = _getDFforReference(df, referenceSubstancePid, mv.Reference_SubstancePid)
    referenceMatches1DRow = referenceMatches1D.getRowByIndex(referenceSubstancePid)
    _updateReferenceDFfromMainDF(referenceSubstancePid=referenceSubstancePid, referenceDf=referenceDf,
                                 referenceMatches1DRow=referenceMatches1DRow,
                                 referenceDeltaScoreCalcMode=referenceDeltaScoreCalcMode,
                                 referenceMatchingScoreCalcMode=referenceMatchingScoreCalcMode,
                                 referenceRelativeSNRCalcMode=referenceRelativeSNRCalcMode)


def _getReferenceDataDict(referenceSubstancePid, df, referenceDeltaScoreCalcMode,
                  referenceMatchingScoreCalcMode, referenceRelativeSNRCalcMode):

        dd = defaultdict(list)
        referenceDf = _getDFforReference(df, referenceSubstancePid, mv.Reference_SubstancePid)

        substanceName = _getNameFromPid(referenceSubstancePid)
        referenceName = substanceName
        dd[mv.Reference_Pid].append(referenceSubstancePid)
        dd[mv.Reference_SubstancePid].append(referenceSubstancePid)
        dd[mv.Reference_SubstanceName].append(substanceName)
        dd[mv.Reference_Name].append(referenceName)
        # apply calculation Functions
        dd[mv.Reference_Score].append(_applyTotScoreCalcMode(referenceDf[mv.SpectrumHit_PeakScore],  referenceDeltaScoreCalcMode))
        dd[mv.Reference_DisplacementScore].append(_applyTotScoreCalcMode(referenceDf[mv.SpectrumHit_PeakDisplacementScore], referenceDeltaScoreCalcMode))
        dd[mv.Reference_MatchScore].append(_applyTotScoreCalcMode(referenceDf[mv.Reference_PeakMatchScore], referenceMatchingScoreCalcMode))
        dd[mv.Reference_MatchingError].append(_applyTotScoreCalcMode(referenceDf[mv.Reference_PeakMatchError],  referenceMatchingScoreCalcMode))
        dd[mv.Control_Relative_SNR].append(_calculateRelativeSNR(referenceDf, columnsHeaders=[mv.Control_PeakSNR], calculationMode=referenceRelativeSNRCalcMode))

        # add other properties
        headers = [mv.Reference_Comment, mv.Reference_Flag_Colour, mv.Reference_Flag_Label, mv.Control_Pid, mv.Target_Pid,
                   mv.Displacer_Pid, mv.SpectrumHit_Name, mv.Sample_Name]
        for header in headers:
            if len(referenceDf[header].values) > 0:
                dd[header].append(referenceDf[header].values[0])
        return dd

def calculate1DspectralSimilarity(spectrumA, spectrumB, limits=None ):
    """
    :param spectrumA:
    :param spectrumB:
    :return:  Float | 0-1 | lineshape similarity  between  spectrumA, spectrumB.
              Score 1: identical spectra, Score 0: no similarity
    """
    from ccpn.core.lib.PeakPickers.PeakSnapping1D import _1DregionsFromLimits
    from ccpn.AnalysisScreen.lib.experimentAnalysis.r2CalcutationMethods import correlateProfiles
    xA, yA =  spectrumA.positions, spectrumA.intensities
    xB, yB = spectrumB.positions, spectrumB.intensities
    if limits is not None:
        xA,yA  =  _1DregionsFromLimits(spectrumA.positions, spectrumA.intensities, limits)
        xB, yB = _1DregionsFromLimits(spectrumB.positions, spectrumB.intensities, limits)
    similarity, *rest = correlateProfiles(yA, yB)
    return similarity

def _getSubstanceCountPerSample(df, pid):
    """
    :param df: matches df
    :param pid the + targetSpectrum pid
    :return int: the total count of substances found in that sample/mixture
    """
    fdf = df[df[mv.Target_Pid] == pid]
    fdf = fdf.drop_duplicates(subset=[mv.Reference_SubstancePid], keep='last')
    return len(fdf)

def _calculatePercPeakMatchSpectrumHit(df, project):
    """
    :param df:
    :param peaks:
    :return:  float. calculate how many peaks they have been matched out of the total available in the peaklist
    """
    peakListPids = df[mv.Target_PeakListPid].values
    if len(peakListPids)>0:
        peakList = project.getByPid(peakListPids[0])
        if peakList:
            peaks = peakList.peaks
            availPeaks = len(peaks)
            foundMatches = len(df[mv.Reference_PeakPid].unique())
            if foundMatches == 0: return 0.0
            return (foundMatches/availPeaks)*100
    return 0.0

def _isWord(string):
    try:
        value =  float(string)
        if value is not None: #this to include also 0 as a digit
            return False
    except ValueError:
        return True

def _converToNonZero(value):
    pass

def _filterDataTable(dataFrame, conditions:dict, sortBy:dict, maxRow=10):
    """
    filter a dataframe based on multiple "&" conditions.
    :param dataFrame: Pandas DataFrame
    :param conditions: dict; Dictionary with following syntax: {str:((str, value),...)}
                E.g.:
                    {
                    headerName1: ((">",0.1),),
                    headerName2: ((">",0.5), ("<=",1)), ## this creates the between range.
                    }
    :param sortBy:  dict; keys: column name (must be present in the dataFrame columns)
                    value: bool,  True or False for Ascending sorting or not
    :param maxRow:  int; The maximum number to display, starting from the top.
    :return: the filtered dataFrame
    """
    headers = conditions.keys()
    if not all([i in dataFrame.columns for i in headers]):
        getLogger().warning('Impossible to apply filters. Check all header names exist in the dataFrame')
        return dataFrame
    _and = " & "
    allowedConditions = list(mv.AllConditionsDict.keys())
    evaluations = []
    for header, conds in conditions.items():
        for condition in conds:
            if not isinstance(condition, (list, tuple)):
                getLogger().warning(f'DataFrame filtering Error. Condition: {condition} not set correctly. See docs for usage.')
            if len(condition) == 2 and condition[0] in allowedConditions:
                if _isWord(condition[1]):
                    value = f"'{condition[1]}'"
                else:
                    value = condition[1]
                theEval = f"{header} {condition[0]} {value}"
                evaluations.append(theEval)
    fullEvaluation = _and.join(evaluations)
    if fullEvaluation is not None and len(fullEvaluation)>0:
        try:
            mask = dataFrame.eval(fullEvaluation)
            dataFrame = dataFrame[mask]
        except Exception as err:
            getLogger().warning(f'DataFrame filtering Error. {err}. Failed filtering conditions {fullEvaluation}')
    sortByKeys, sortByAscs = [], []
    for sortByKey, value in sortBy.items():
        if sortByKey in dataFrame.columns:
            sortByKeys.append(sortByKey)
            sortByAscs.append(value)
    dataFrame = dataFrame.sort_values(sortByKeys, ascending=sortByAscs)
    if maxRow:
        return dataFrame.head(maxRow)
    else:
        return dataFrame

def _calculatePercPeakMatch(df, project):
    """
    :param df:
    :param peaks:
    :return:  float. calculate how many peaks they have been matched out of the total available in the peaklist
    """
    peakListPids = df[mv.Reference_PeakListPid].values
    if len(peakListPids)>0:
        peakList = project.getByPid(peakListPids[0])
        if peakList:
            peaks = peakList.peaks
            availPeaks = len(peaks)
            foundMatches = len(df[mv.Reference_PeakPid].unique())
            if foundMatches == 0: return 0.0
            # return  availPeaks
            return (foundMatches/availPeaks)*100
    return 0.0

def _applyFuncToDf(df, func, resultHeader:str, headers) -> pd.DataFrame:
    """
    :param df: pd.DataFrame. the dataframe of interest, E.G. PeakMatches1D
    :param func: the function to apply to the arrays to get the desired result. E.G. percentageChange. The function must take two args.
    :param resultHeader: str. header name where to add the results. existing header or will create a new one.
    :param headers: list of headers to use as variable for the func.
    :return: df
    """
    if pd.Series(headers).isin(df.columns).all():
        with np.errstate(all='ignore'):
            arrays = [] # prepare data for avoiding unsupported operations
            for h in headers:
                a = df[h].values
                if None in a:
                    a[a==None] = np.inf # this avoids Numpy Type errors
                arrays.append(np.array(list(a))) # this conversion to a new array avoids any Zero Div Errors not trapped by the context

            df[resultHeader] = func(*arrays)
    return df

def _getReferenceScoreThreshold(referenceDF, _sigma = 3):
    scores = referenceDF[mv.Reference_Score]
    return _sigma * scores.std()

def _getDefaultThreshold(referenceDF, header, _sigma = 3):
    v = referenceDF[header]
    return _sigma * v.std()

def _getUniqueID(splitter='-'):
    _id = uuid.uuid4()
    shortID = str(_id).split(splitter)[-1]
    return str(shortID)

def _getID(value, currrentValues):
    if not pd.isna(value):  # there is already an ID, don't change it.
        return value
    _id = _getUniqueID()
    while _id in currrentValues:
        _id = _getID(value, currrentValues)
    return str(_id)

### used for calculating confidence of matching
def _findClosestShifts(a, value, limit):
    a = np.asarray(a)
    shifts = abs(a)-abs(value)
    i = abs(shifts) <= limit
    result = abs(shifts)[i]
    return result

def _getMatchingScoreClassifier(testTrainingFile=None, theClassifier=DecisionTreeClassifier, trainingClassifierType=mv.F):
    # Warning this is still a very experimental mechanism.
    """
    TODO remove this. Use only from the HitAnalysis or main object MatchingClassifier
    :param testTrainingFile:
    :return: The trained classifier based on the testTrainingFile
    """
    mc = None
    try:
        if testTrainingFile is None:
            testTrainingFile = getDefaultTrainingMatchingClassifierFilePath(experimentTypeName=trainingClassifierType)
        df = MatchingClassifier.readTrainingDataset(testTrainingFile)
        dd = DefaultClassifiersInputs.get(theClassifier)
        mc = MatchingClassifier(theClassifier, **dd)
        mc.setTrainingData(df, fit=True)
    except Exception as err:
        getLogger().warn('Error in setting the matching classifier %s' %err)
    return mc


def _guessOverlapsParameters(xs, factor=2):
    """
    Used for calculating the initial parameter for the matching classifier.
    """
    xs = np.array(xs)
    ss = abs(np.ediff1d(xs))
    ss = ss[ss > ss.min()]
    return ss.min()*factor

def _getConfidenceScoreForPeaks(matchingClassifier, referencePeak, targetPeak, refOvT=0.01, tarOvT=0.001):
    from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.ConfidenceScoreDataBuilder import ScreenMatchFeatures as sm
    testData = sm.getFeaturesData(referencePeak, targetPeak, refOvT, tarOvT)
    testData = testData[testData.columns[0:-1]]
    predictions = matchingClassifier.predict(testData.values)
    score = matchingClassifier.score()
    if len(predictions)==1:
        return (predictions[0], score)
    return (predictions, score)

def _fillCommonPeakProperies(pdRow, prefix, peak, fetchSuPidFromPkAnnotation=True):

    pdRow[prefix + mv.Peak + mv.Pid] = peak.pid
    pdRow[prefix + mv.Peak + mv.Height] = peak.height
    pdRow[prefix + mv.Peak + mv.Position] = peak.position[0]
    pdRow[prefix + mv.Peak + mv.LW] = peak.lineWidths[0]
    pdRow[prefix + mv.Peak + mv.Volume] = peak.volume
    pdRow[prefix + mv.Peak + mv.SNR] = peak.signalToNoiseRatio
    pdRow[prefix + mv.Pid] = peak.peakList.spectrum.pid
    pdRow[prefix + mv.PeakList+mv.Pid] = peak.peakList.pid
    pdRow[prefix + mv.Colour] = peak.peakList.spectrum.sliceColour
    # _updateSuPidFromPk(fetchSuPidFromPkAnnotation, pdRow, peak, prefix)
    substance = _getSubstanceFromPk(peak, prefix, fetchSuPidFromPkAnnotation=fetchSuPidFromPkAnnotation)
    if substance is not None:
        pdRow[mv.Reference_SubstancePid] = substance.pid
        pdRow[mv.Reference_SubstanceName] = substance.name

def _fillCommonPeakProperies_(df, rowId, prefix, peak, fetchSuPidFromPkAnnotation=True):

    df.loc[rowId, prefix + mv.Peak + mv.Pid] = peak.pid
    df.loc[rowId, prefix + mv.Peak + mv.Height] = peak.height
    df.loc[rowId, prefix + mv.Peak + mv.Position] = peak.position[0]
    df.loc[rowId, prefix + mv.Peak + mv.LW] = peak.lineWidths[0]
    df.loc[rowId, prefix + mv.Peak + mv.Volume] = peak.volume
    df.loc[rowId, prefix + mv.Peak + mv.SNR] = peak.signalToNoiseRatio
    df.loc[rowId, prefix + mv.Pid] = peak.peakList.spectrum.pid
    df.loc[rowId, prefix + mv.PeakList+mv.Pid] = peak.peakList.pid
    df.loc[rowId, prefix + mv.Colour] = peak.peakList.spectrum.sliceColour
    substance = _getSubstanceFromPk(peak, prefix, fetchSuPidFromPkAnnotation=fetchSuPidFromPkAnnotation)
    if substance is not None:
        df.loc[rowId, mv.Reference_SubstancePid] = substance.pid
        df.loc[rowId, mv.Reference_SubstanceName] = substance.name

def _fetchSubstanceFromReferenceSpectrum(spectrum):
    substance = None
    if len(spectrum.referenceSubstances) == 1:
        substance = spectrum.referenceSubstances[-1]
    return substance

def _getSubstanceFromPk( peak, prefix, fetchSuPidFromPkAnnotation=True, substancesDict=None):
    if not substancesDict:
        substancesDict = SubstanceNames()
    substance = None
    if prefix == mv.Reference_:  # add link to substance
        if fetchSuPidFromPkAnnotation:
            project = peak.project
            annotation = peak.annotation
            if annotation is not None:
                # check if A Substance Splitter is present. annotation  is in the format: SubstanceName_AnyTag.
                #  Need to check for multiple splitters....
                if mv.SubstanceSplitter in annotation:
                    substanceName, *tags = annotation.split(mv.SubstanceSplitter)
                    substance = substancesDict.get(substanceName)
                else:
                    substance = substancesDict.get(annotation)
            else:
                substance = _fetchSubstanceFromReferenceSpectrum(peak.peakList.spectrum)
        else:
            substance = _fetchSubstanceFromReferenceSpectrum(peak.peakList.spectrum)

    return substance


def _fillCommonPeakProperiesOnRowDict(pdRow, referencePeak, controlPeak, targetPeak, displacerPeak):
    for peak, prefix in zip([referencePeak, controlPeak, targetPeak, displacerPeak],
                            [mv.Reference_, mv.Control_, mv.Target_, mv.Displacer_]):
        if peak is not None:
            _fillCommonPeakProperies(pdRow, prefix, peak)


def mergeDefaultDicts(d,d1):
    for k,v in d1.items():
        if (k in d):
            d[k].extend(d1[k])
        else:
            d[k] = d1[k]
    return d

def _writeMatchesDictToFrame(matches, substancesDict=None):
    if not substancesDict:
        substancesDict = SubstanceNames()
    dd = defaultdict(list)
    for match in matches:
        referencePeak, controlPeak, targetPeak, displacerPeak = match
        i = _getUniqueID()
        snapFlagTexts = []
        for peak, prefix in zip(match, [mv.Reference_, mv.Control_, mv.Target_, mv.Displacer_]):
            if peak is None:
                dd[prefix + mv.Peak + mv.Pid].append(None)
                dd[prefix + mv.Peak + mv.Height].append(None)
                dd[prefix + mv.Peak + mv.Position].append(None)
                dd[prefix + mv.Peak + mv.LW].append(None)
                dd[prefix + mv.Peak + mv.Volume].append(None)
                dd[prefix + mv.Peak + mv.SNR].append(None)
                dd[prefix + mv.Pid].append(None)
                dd[prefix + mv.PeakList + mv.Pid].append(None)
                dd[prefix + mv.Colour].append(None)
            else:
                dd[ prefix + mv.Peak + mv.Pid].append(peak.pid)
                dd[ prefix + mv.Peak + mv.Height].append(peak.height)
                dd[ prefix + mv.Peak + mv.Position].append(peak.position[0])
                dd[ prefix + mv.Peak + mv.LW].append(peak.lineWidths[0])
                dd[ prefix + mv.Peak + mv.Volume].append(peak.volume)
                dd[ prefix + mv.Peak + mv.SNR].append(peak.signalToNoiseRatio)
                dd[ prefix + mv.Pid].append(peak.peakList.spectrum.pid)
                dd[ prefix + mv.PeakList + mv.Pid].append(peak.peakList.pid)
                dd[ prefix + mv.Colour].append(peak.peakList.spectrum.sliceColour)
                _snapFlag = peak._snapFlag
                if _snapFlag is not None and _snapFlag < 0 and peak.figureOfMerit>=1:
                    snapFlagTexts.append(_SnapFlag(_snapFlag).shortDescription)

        substance = _getSubstanceFromPk(referencePeak, prefix=mv.Reference_, substancesDict=substancesDict)
        if substance is not None:
            dd[mv.Reference_SubstancePid].append(substance.pid)
            dd[mv.Reference_SubstanceName].append(substance.name)
        else:
            dd[mv.Reference_SubstancePid].append(None)
            dd[mv.Reference_SubstanceName].append(None)
        targetSpectrum = targetPeak.spectrum
        dd[ mv.SpectrumHit_Name].append(targetSpectrum.name)  # spectrumHit Info are derived from targetSpectrum
        dd[ mv.ExperimentType_Name].append(targetSpectrum.experimentType)
        if targetSpectrum.sample:
            dd[ mv.Sample_Name].append(targetSpectrum.sample.name)
        else:
            dd[mv.Sample_Name].append(None)
        peakScore = _getScoreForHeights(controlPeak, targetPeak)
        dd[mv.SpectrumHit_PeakScore].append(peakScore)
        reftarDeltaShift = referencePeak.position[0] - targetPeak.position[0]
        dd[ mv.Reference_PeakDeltaShift].append(reftarDeltaShift)
        dd[ mv.Reference_PeakAbsDeltaShift].append(abs(reftarDeltaShift))
        dd[ mv.Control_PeakFoM].append(controlPeak.figureOfMerit)
        if controlPeak.figureOfMerit == 0 or referencePeak.figureOfMerit == 0:
            dd[ mv.Reference_Flag_Label].append(mv.EXCLUDED)
        else:
            dd[mv.Reference_Flag_Label].append(None)
        dd[ mv.Reference_PeakIsConfirmed].append(False)
        dd[ mv.Reference_Similarity].append(None)
        dd[ mv._ID].append(i)
        _snapFlags = ''
        # Flag a situation when an unsnapped peak might be a Hit.
        if targetPeak is not None and controlPeak is not None:
            if controlPeak._snapFlag is not None and targetPeak._snapFlag is not None:
                if controlPeak._snapFlag > 0 and targetPeak._snapFlag < 0:
                    if (controlPeak.height > controlPeak.spectrum.noiseLevel and
                            targetPeak.height < targetPeak.spectrum.noiseLevel):
                            _snapFlags += 'Target below NoiseLevel. Control above NoiseLevel. '

        _snapFlags += _SnapFlag._mergeShortDescriptions(snapFlagTexts)
        dd[mv.Reference_Comment].append(_snapFlags)

    return dd

def _getScoreForHeights(controlPeak, targetPeak, engine=pa.RelativeChange):
    score = None
    controlHeight = controlPeak.height
    targetHeight = targetPeak.height
    if controlHeight == 0 or controlHeight is None:
        return None
    if targetHeight == 0 or targetHeight is None:
        return None
    if not hasattr(engine, 'calculate'):
        return None
    func = getattr(engine, 'calculate')
    try:
        score = func(controlHeight, targetHeight)
    except Exception as err:
        getLogger().warning(f'Error calculating score for {controlPeak} and {targetPeak}. {err}')
    return score

def _fillPeakMatches1D(peakMatches1D, referencePeak, controlPeak, targetPeak, displacerPeak,
                       matchingClassifier=None, refTarDeltaShiftTolerance=0.5):
    pdRow = peakMatches1D.getRowTemplate()
    _fillCommonPeakProperiesOnRowDict(pdRow, referencePeak, controlPeak, targetPeak, displacerPeak)
    targetSpectrum = targetPeak.peakList.spectrum
    pdRow[mv.SpectrumHit_Name] = targetSpectrum.name  # spectrumHit Info are derived from targetSpectrum
    pdRow[mv.ExperimentType_Name] = targetSpectrum.experimentType
    if targetSpectrum.sample:
        pdRow[mv.Sample_Name] = targetSpectrum.sample.name
    pdRow[mv.SpectrumHit_PeakScore] = _getScoreForHeights(controlPeak, targetPeak)
    reftarDeltaShift = referencePeak.position[0] - targetPeak.position[0]
    pdRow[mv.Reference_PeakDeltaShift] = reftarDeltaShift
    pdRow[mv.Reference_PeakAbsDeltaShift] = abs(reftarDeltaShift)
    pdRow[mv.Control_PeakFoM] = controlPeak.figureOfMerit

    # if figureOfMerit == 0 exclude from calculations
    if controlPeak.figureOfMerit == 0 or referencePeak.figureOfMerit == 0:
        pdRow[mv.Reference_Flag_Label] = mv.EXCLUDED
    if matchingClassifier:
        try:
            prediction, score = _getConfidenceScoreForPeaks(matchingClassifier, referencePeak, targetPeak, refOvT=0.005, tarOvT=0.005)
            from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.ConfidenceScoreDataBuilder import MatchingPeaksError
            mpe = MatchingPeaksError([referencePeak, targetPeak, controlPeak, displacerPeak], intraLimits=[0.02])
            matchingError = round(mpe.calculateErrorScore(),4)
            pdRow[mv.Reference_PeakMatchScore] = prediction
            pdRow[mv.Reference_PeakMatchError] = matchingError
        except Exception as e: getLogger().warn('Matching score not available. Error: %s' %e)
    pdRow[mv.Reference_PeakIsConfirmed] = False
    pdRow[mv.Reference_Similarity] = None
    pdRow[mv.Reference_ShiftedOverTolerance] = abs(reftarDeltaShift)>refTarDeltaShiftTolerance
    peakMatches1D.loc[_getUniqueID()] = pdRow  # add row to df


def _fillPartiallyPeakMatches1D(peakMatches1D, controlPeak, targetPeak):
    # pdRow = peakMatches1D.getRowTemplate()
    df = peakMatches1D
    i = _getUniqueID()
    for peak, prefix in zip([controlPeak, targetPeak], [mv.Control_, mv.Target_]):
        _fillCommonPeakProperies_(df, i , prefix, peak)
    targetSpectrum = targetPeak.peakList.spectrum
    df.loc[i, mv.SpectrumHit_Name] = targetSpectrum.name  # spectrumHit Info are derived from targetSpectrum
    df.loc[i, mv.ExperimentType_Name] = targetSpectrum.experimentType
    if targetSpectrum.sample:
        df.loc[i, mv.Sample_Name] = targetSpectrum.sample.name
    df.loc[i, mv.SpectrumHit_PeakScore] = _getScoreForHeights(controlPeak, targetPeak)
    df.loc[i, mv.Reference_PeakIsConfirmed] = False
    df.loc[i, mv.Reference_Flag_Label] = mv.EXCLUDED

def _addUnmatchedSubstancesToDataFrame(peakMatches1D, controlSpectra, targetSpectra, displacerSpectra, sampleReferenceSingletons):

    from ccpn.core.Spectrum import Spectrum
    from ccpn.util.Common import  _getObjectsByPids

    if not len(controlSpectra) == len(targetSpectra) and len(controlSpectra)==len(displacerSpectra):
        getLogger().warning('Adding unmatched Substances to dataset failed. Spectra count mismatch.')
        return peakMatches1D
    if not len(targetSpectra)> 0:
        getLogger().warning('Adding unmatched Substances to dataset failed. Target Spectra not given.')
        return peakMatches1D

    project = targetSpectra[0].project
    currentReferencesDF = peakMatches1D[mv.Reference_Pid]
    currentReferencesDF = currentReferencesDF.dropna(inplace=False)
    currentReferences = _getObjectsByPids(project, currentReferencesDF.values)

    for controlSpectrum, targetSpectrum, displacerSpectrum in tqdm(zip(controlSpectra, targetSpectra, displacerSpectra),
                                                                   total=len(targetSpectra)):
        references = sampleReferenceSingletons.get(targetSpectrum.sample.pid, [])
        for reference in references:
            if isinstance(reference, Spectrum):
                if reference not in currentReferences:
                    substance = _fetchSubstanceFromReferenceSpectrum(reference)
                    _ID = _getUniqueID()
                    peakMatches1D.loc[_ID, mv.Reference_Pid] = reference.pid
                    if substance:
                        peakMatches1D.loc[_ID, mv.Reference_SubstancePid] = substance.pid
                        peakMatches1D.loc[_ID, mv.Reference_SubstanceName] = substance.name
                    peakMatches1D.loc[_ID, mv.Control_Pid] = controlSpectrum.pid
                    peakMatches1D.loc[_ID, mv.Target_Pid] = targetSpectrum.pid
                    if displacerSpectrum is not None:
                        peakMatches1D.loc[_ID, mv.Displacer_Pid] = displacerSpectrum.pid
                    if targetSpectrum.sample is not None:
                        peakMatches1D.loc[_ID, mv.Sample_Name] = targetSpectrum.sample.name
                    peakMatches1D[_ID, mv.Reference_Flag_Label] = mv.UNMATCHED
                    peakMatches1D.loc[_ID, mv._ID] = _ID
        return peakMatches1D


def _getMatchedReferenceAndTargetPeaks( referencePeaks, controlPeaks, targetPeaks, displacerPeaks,
                                       matchingClassifier=None, matchingEngine=NearestMatch):
    refTargMatches = match1Dpeaks(referencePeaks, targetPeaks, engine=matchingEngine)
    matchedReferencePeaks = []
    matchedTargetPeaks = []
    matches = []
    for refTargMatchedPair in refTargMatches:
        referencePeak, matchedTargetPeak = refTargMatchedPair
        for i, (controlPeak, targetPeak, displacerPeak) in enumerate(zip(controlPeaks, targetPeaks, displacerPeaks)):
            if matchedTargetPeak == targetPeak:
                matches.append((referencePeak, controlPeak, targetPeak, displacerPeak))
                matchedReferencePeaks.append(referencePeak)
                matchedTargetPeaks.append(matchedTargetPeak)
    dd = _writeMatchesDictToFrame(matches=matches, substancesDict=None)
    return matchedReferencePeaks, matchedTargetPeaks, dd

def _getSGDict(referencesSpectrumGroup=None, controlSpectrumGroup=None,
                targetSpectrumGroup=None, displacerSpectrumGroup=None) -> dict:
    """ Get a dict of SpectrumGroups to add as metaData to the dataTable."""
    sgDict = {}
    sgs = [referencesSpectrumGroup, controlSpectrumGroup, targetSpectrumGroup, displacerSpectrumGroup]
    if len(sgs) != len(mv.SGsPrefixes):
        getLogger().warning('Length mismatch between given spectrumGroups and Common Prefixes  ')
    for key, sg in zip(mv.SGsPrefixes, sgs):
        if sg is not None:
            sgDict[key] = sg.pid
    return sgDict


def _addPlaceHolders(df, referenceSG=None, controlSG=None, targetSG=None, displacerSG=None,
                     getReferencesFromSample=True):
    """

    A placeholder is a row containing the minimum amount of information needed to organise the Substance/Sample
    related spectra on GUI Tables.
    Setup dataFrame so that each row has a Reference-Control-Target-Displacer pointer
    from the given SpectrumGroup spectra.
    This will allow the HitAnalyis module table to display all spectra in the correct order facilitating
    the manual/semi-automatic analysis and identification of matches.
    Minimal necessary columns are:

    :param df: the main dataframe of instance PeakMatches1D
    :param referenceSG: Mandatory. the spectrumGroup containing the reference Spectra.
    :param controlSG:   Mandatory. the spectrumGroup containing the Control Spectra.
    :param targetSG:    Mandatory. the spectrumGroup containing the Target Spectra.
    :param displacerSG: Optional.  the spectrumGroup containing the Displacer Spectra.
    :param getReferencesFromSample: Fetch the reference spectra from the Link
                                    targetSpectrum.Sample > SampleComponents > Substances > reference Spectra

    # MinimalColumns = [
                   'Reference_Pid','Control_Pid','Target_Pid','Displacer_Pid', # spectra Pids from SGs
                   'Reference_Substance_Name','Reference_Substance_Pid', '_IsPlaceHolder','_ID'
                   ]

    """
    from ccpn.AnalysisScreen.lib.experimentAnalysis.Common import _getReferencesFromSample

    ##### error checking #####
    if not all([controlSG, targetSG]):
        getLogger().warning('Cannot setup Data without Control/Target SpectrumGroup')
        return df

    controlSpectra = controlSG.spectra
    targetSpectra = targetSG.spectra
    displacerSpectra = []  # not mandatory
    referenceSpectra = []  # not mandatory

    if len(controlSpectra) == 0:
        getLogger().warning('Cannot setup Data without Control/Target Spectra')
        return df
    if not displacerSG:
        displacerSpectra = [None]*len(controlSpectra) # make the same length of other Groups
    else:
        displacerSpectra = displacerSG.spectra
    if not referenceSG:
        referenceSpectra = [None]*len(controlSpectra) # make the same length of other Groups
    else:
        referenceSpectra = referenceSG.spectra
        getReferencesFromSample = False # we have the reference Spectra. dont fetch from sample link

    allSpectraGroups = [controlSpectra, targetSpectra, displacerSpectra]
    spectraLenghts = [len(ll) for ll in allSpectraGroups]
    if not len(set(spectraLenghts)) == 1:
        getLogger().warning('Cannot setup Data with a spectra count mismatched among SpectrumGroups')
        return df

    ####### ok to continue #######
    for i, (controlSP, targetSP, displacerSP) in enumerate(zip(*allSpectraGroups)):
        _ID = _getUniqueID()
        if getReferencesFromSample: #get the singleton from the target spectrum linked sample
            references = _getReferencesFromSample(targetSP.sample)
            for j, singletonRef in enumerate(references):
                substance = _fetchSubstanceFromReferenceSpectrum(singletonRef)
                _ID = _getUniqueID()
                if singletonRef in referenceSpectra:
                    df.loc[_ID, mv.Reference_Pid] = singletonRef.pid
                if substance:
                    df.loc[_ID, mv.Reference_SubstancePid] = substance.pid
                    df.loc[_ID, mv.Reference_SubstanceName] = substance.name
                df.loc[_ID, mv.Control_Pid] = controlSP.pid
                df.loc[_ID, mv.Target_Pid] = targetSP.pid
                if displacerSP is not None:
                    df.loc[_ID, mv.Displacer_Pid] = displacerSP.pid
                if targetSP.sample is not None:
                    df.loc[_ID, mv.Sample_Name] = targetSP.sample.name
                df.loc[_ID, mv._ID] = _ID
                df.loc[_ID, mv._IsPlaceHolder] = True

        else:
            try:
                referenceSP = referenceSpectra.pop(i)
                if referenceSP:
                    df.loc[_ID, mv.Reference_Pid] = referenceSP.pid
            #         need to check if I can fetch the substance from
            except:
                getLogger().warning('Cannot fully setup dataSet. Reference Spectrum not found')
            df.loc[_ID, mv.Control_Pid] = controlSP.pid
            df.loc[_ID, mv.Target_Pid] = targetSP.pid
            df.loc[_ID, mv._ID] = _ID
            df.loc[_ID, mv._IsPlaceHolder] = True

    return df


def _removePlaceHolders(df):
    """
    Filter out all placeholders from the DataFrame.
    """
    if mv._IsPlaceHolder in df.columns:
        df = df[~df[mv._IsPlaceHolder].astype(bool)]
    return df


def _removeRows4EmptyColumns(df, columns):
    """
    Remove rows where are missing the values for given columns. Return the filtered dataframe
    """
    df = df.dropna(subset=columns, how='all')
    return df

def _removeRows4DuplicatedColumns(df, columns):
    """
    Remove rows where are duplicated values for given columns. Return the filtered dataframe
    """
    df = df.drop_duplicates(subset=columns, keep='last')
    return df

########################################################################
################## Links to DataTables and data objects ################
########################################################################


def getDataFrameFromScreeningDataTable(dataTable):
    """
    Get a screening matching Dataframe from a ccpn DataTable.
    The dataFrame containing the Matching Pandas DataFrame is stored in the Data object of a dataset.
    """
    if dataTable is not None and not dataTable.isDeleted:
        df = dataTable.data
        if isinstance(df, pd.DataFrame):
            return df


def _getSpectrumGroupFromDict(project, sgDict,  keyName):
    """
    Get a spectrumGroup from a dict of pids.
    """
    try:
        sg = project.getByPid(sgDict.get(keyName))
        return sg
    except Exception as e:
        getLogger().debug2('No spectrumGroup found for %s. Error: %s' %(keyName,e))


def updateSGroupsInMatchingDataTable(dataTable, sgDict):
    """
    Update the spectrumGroups in DataTable metadata
    """
    if dataTable is not None and not dataTable.isDeleted:
        if isinstance(sgDict, dict):
            dataTable.setMetadata(mv.SGpids, sgDict)

def _newDTfromDF(dataFrame, project, dsName, sgDict=None):
    from ccpn.core.lib.ContextManagers import undoBlockWithoutSideBar
    from ccpn.core.DataTable import DataTable
    with undoBlockWithoutSideBar():
        dsName = DataTable._uniqueName(project, name=dsName)
        dataTable = project.newDataTable(name=dsName, data=dataFrame, comment=mv.DSkey)
        dataTable.setMetadata(mv._ParentTable, None)
        dataTable.setMetadata(mv._HitAnalysisSourcePipeline, None)
        dataTable.setMetadata(mv.SGpids, sgDict)
        dataTable.setMetadata(mv.DataTableType, mv.DSkey)

    return dataTable

def _upgradeColumns(df, newDfType):
    """
    Ensure columns in older df versions are updated to the latest DFtype.
    :param df:
    :param newDfType:
    :return: df with added missing columns according to newDfType
    """
    dff = df.copy()
    dfCols = dff.columns
    newDf = newDfType()
    latestDfCols = newDf.columns
    missC = latestDfCols.difference(dfCols)
    if len(missC)>0:
        dff[missC] = [None] * len(missC)
        del newDf
    dff.__class__ = PeakMatches1D
    return dff

def _updateDataTableFrame(dataTable, dataframe, sgDict=None):
    getLogger().info('Saving data in DataTable.')
    if dataTable is not None:
        if not isinstance(dataframe, PeakMatches1D):
            if dataframe.empty:
                getLogger().critical('Saving an empty dataFrame in DataTable. Skipped.')
                return
            dataframe.__class__ = PeakMatches1D
        dataframe = _upgradeColumns(dataframe, PeakMatches1D)
        dataTable.data = dataframe
        updateSGroupsInMatchingDataTable(dataTable, sgDict)

def _getScreeningDatatables(project):
    """
    :return: a list of Datasets containing the specific uuid. These are used for storing screening dataFrames.
    """
    screeningDataTables = []
    for dt in project.dataTables:
        if dt.isDeleted:
            continue
        if dt.getMetadata(mv.DataTableType)==mv.DSkey:
            screeningDataTables.append(dt)
    return screeningDataTables

def _mergeDataFrames(dfs, mergeOnHeaderNames, headerSuffixes=None, ):
    """
    implementation of merging multiple dataframes. Internal Pandas deals only with two DF at the time.
    :param dfs: a list of dataframes to be merged
    :param mergeOnHeaderNames: list of header names where to merge the dataframes
    :param headerSuffixes: extra suffix to add to the columns to added to the new merged dataframe.
                            if None, added "_incrementalCount"

    :return:
        DF1              DF2               DF3
    a | b | c    +    a | b | c    +    a | b | c

    merge on ['a', 'b'] and add suffixes ['_DF1', '_DF2', '_DF3',]

    result:

                  DF
    a | b | c_DF1 | c_DF2 | c_DF3 |


    """
    from functools import reduce

    if headerSuffixes is None:
        headerSuffixes = []
        for i, df in enumerate(dfs):
            suffix = df.columns.name or f'_{i}'
            headerSuffixes.append(suffix)

    ## first rename all identical headers among dataframes so that can be distinguished,
    ## except the one where we need to merge on.
    for df, headerSuffix in zip(dfs, headerSuffixes):
        columnsToRename = [cc for cc in df.columns if cc not in mergeOnHeaderNames]
        newColumnNames = {oldName: oldName + headerSuffix for oldName in columnsToRename}
        df.rename(columns=newColumnNames, inplace=True)
    mergedFrame = reduce(lambda left, right: pd.merge(left, right, how='outer', on=mergeOnHeaderNames), dfs)
    return mergedFrame

#####################################################################################################################
#########################################  Mock Data  ###############################################################
#####################################################################################################################

def _getMockPeakMatches1D(maxSubstances=10, maxPeaksPerSU=10, calculateScores=True):
    """
    :return: A mock PeakMatches1D dataframe for testing purposes
           # scores are calculated on the testing routines.
    """
    ppmSignalRange_19F = - np.arange(50, 90, 0.09)
    data = PeakMatches1D()
    seenPositions = []
    for i in range(maxSubstances):
        for j in np.linspace(0.1, 0.9, maxPeaksPerSU):
            pos = random.choice(ppmSignalRange_19F)
            while pos in seenPositions:
                pos = random.choice(ppmSignalRange_19F)
            seenPositions.append(pos)
            lw = random.choice(np.arange(0.01, 0.05, 0.001))
            ij =  str('%s'%(i+j)).replace('.','')
            data.loc[(i+j), mv.Reference_PeakHeight] = 100*random.random()
            data.loc[(i+j), mv.Reference_PeakVolume] = 1000*random.random()
            data.loc[(i+j), mv.Reference_PeakPosition] = pos
            data.loc[(i+j), mv.Reference_PeakLw] = random.choice(np.arange(0.01, 0.05, 0.001))
            data.loc[(i+j), mv.Reference_PeakSNR] = 30*random.random()
            data.loc[(i+j), mv.Reference_PeakIsConfirmed] = False
            data.loc[(i+j), mv.Target_PeakPosition] = pos
            data.loc[(i+j), mv.Target_PeakHeight] = 800*random.random()
            data.loc[(i+j), mv.Target_PeakVolume] = 750*random.random()
            data.loc[(i+j), mv.Target_PeakLw] =  lw
            data.loc[(i+j), mv.Target_PeakSNR] = 14*random.random()
            data.loc[(i+j), mv.Control_PeakPosition] = pos
            data.loc[(i+j), mv.Control_PeakHeight] = 1000*random.random()
            data.loc[(i+j), mv.Control_PeakVolume] = 950*random.random()
            data.loc[(i+j), mv.Control_PeakLw] =  lw
            data.loc[(i+j), mv.Control_PeakSNR] = 14*random.random()
            data.loc[(i+j), mv.Displacer_PeakPosition] = pos
            data.loc[(i+j), mv.Displacer_PeakHeight] = 950*random.random()
            data.loc[(i+j), mv.Displacer_PeakVolume] = 9500*random.random()
            data.loc[(i+j), mv.Displacer_PeakLw] =  lw
            data.loc[(i+j), mv.Displacer_PeakSNR] = 14*random.random()
            data.loc[(i+j), mv.Reference_PeakPid] = 'Reference_PeakPid_%s'%(ij)
            data.loc[(i+j), mv.Control_PeakPid] = 'Control_PeakPid_%s'%(ij)
            data.loc[(i+j), mv.Target_PeakPid] = 'Target_PeakPid_%s'%(ij)
            data.loc[(i+j), mv.Reference_PeakListPid] = 'Reference_PeakListPid_%s'%i
            data.loc[(i+j), mv.Reference_SubstancePid] = 'SU:Substance_%s'%i
            data.loc[(i+j), mv.Reference_SubstanceName] = 'Substance_%s'%i
            data.loc[(i+j), mv.Reference_Pid] = 'SP:Reference_Pid_%s'%i
            data.loc[(i+j), mv.Control_Pid] = 'SP:Control_Pid_%s'%i
            data.loc[(i+j), mv.Target_Pid] = 'SP:Target_Pid_%s'%i
            data.loc[(i+j), mv.Target_PeakListPid] = 'PL:Target_PeakListPid_%s'%i
            data.loc[(i+j), mv.Control_PeakListPid] = 'PL:Control_PeakListPid_%s'%i
            data.loc[(i+j), mv.Sample_Name] = 'Sample_Name_%s'%i
            data.loc[(i+j), mv.SpectrumHit_Name] = 'SpectrumHit_Name_%s'%i
            data.loc[(i+j), mv.ExperimentType_Name] = 'ExperimentType_Name_%s'%i
            data.loc[(i+j), mv.SpectrumHit_Score] = 'SpectrumHit_Score_%s'%i
            data.loc[(i+j), mv.Reference_Colour] = '#000000'
            data.loc[(i+j), mv.Control_Colour] = '#000000'
            data.loc[(i+j), mv.Target_Colour] = '#000000'
            data.loc[(i+j), mv.Reference_Flag_Colour] = mv.HitFlags.get(mv.HIT)
            data.loc[(i+j), mv._ID] = ij
    data.set_index(data[mv._ID], inplace=True, drop=False)
    if calculateScores:
        data = reCalculateScoresByMode(data,
                                  mode=mv.Height,
                                  funcName=pa.RelativeChange.MethodName,
                                  calculation=mv.CalculationEngine)
    return data

def _getSubstancesMockData(maxSubstances=10, maxPeaksPerSU=10):
    data = _getMockPeakMatches1D(maxSubstances=maxSubstances, maxPeaksPerSU=maxPeaksPerSU)
    pids = data[mv.Reference_SubstancePid].dropna().unique()

    data = reCalculateScoresByMode(data,
                                   mode=mv.Height,
                                   funcName=pa.RelativeChange.MethodName,
                                   calculation=mv.CalculationEngine)
    suData = buildSubstancesDataFrame(df=data,
                                      referenceSubstancePids=pids, )
    return suData


def _createMatchingDF(sourcePeakLists, matchingPeakLists,
                   matchingEngine=NearestMatch, trainingClassifierType=mv.F,  rawDataDict=None):
    """
    _internal. Used to align two spectra based on the best matches between  pairs of peaks 
    Given an equal length of two peakLists, create a  screening matching dataSet.
    """
    project = sourcePeakLists[0].project
    peakMatches1D =  PeakMatches1D()

    dDict =  defaultdict(list)
    unmatchedTargetControlPeaks = []
    unmatchedPeaks = []
    for controlPeakList, targetPeakList in zip(sourcePeakLists, matchingPeakLists):
        if not len(controlPeakList.peaks) == len(targetPeakList.peaks):
            # Deal with a mismatch, although it can lead to ambiguity.
            getLogger().error('%s: Peak count mismatched between peakLists: %s,%s. '  'Make sure the two peakLists have the same number of comparable peaks. Skipped.')
            continue
        controlPeaks = controlPeakList.peaks
        targetPeaks = targetPeakList.peaks
        ## do the actual match and fill dataframe
        groupPeaks = [controlPeaks, targetPeaks, controlPeaks, targetPeaks]
        matchedReferencePeaks, matchedTargetPeaks, dd = _getMatchedReferenceAndTargetPeaks(*groupPeaks, matchingEngine=matchingEngine)
        dDict = mergeDefaultDicts(dDict, dd)
        ## add unmatched References peaks on dataset but only if Figure of Merit is > 0
        unmatchedPeaks += [p for p in controlPeaks if p not in matchedReferencePeaks]
        ## add unmatched Target-Control peaks on dataset, even if are not assigned to any peak. (Requested)
        for controlPeak, targetPeak in zip(controlPeaks, targetPeaks):
            if targetPeak not in (list(set(matchedTargetPeaks))):
                unmatchedTargetControlPeaks.append((controlPeak, targetPeak))
    df = pd.DataFrame(dDict)
    peakMatches1D[df.columns] = df.values
    ## add the unmacthed
    for peaks in unmatchedTargetControlPeaks:
        controlPeak, targetPeak = peaks
        _fillPartiallyPeakMatches1D(peakMatches1D, controlPeak, targetPeak)
    for refPeak in unmatchedPeaks:
        i = _getUniqueID()
        _fillCommonPeakProperies_(peakMatches1D, i, mv.Reference_, refPeak)
    peakMatches1D._applyID()
    peakMatches1D.set_index(mv._ID, drop=False, inplace=True)
    peakMatches1D[mv._IsPlaceHolder] = False
    # add Matching scores
    conditionData = _getMatchingConditionsData(experimentTypeName=trainingClassifierType)
    peakMatches1D = _recalculateMatchingScoresData(project, peakMatches1D, conditionData, intraLimits=[0.005], rawDataDict=rawDataDict)
    return peakMatches1D


def _getReferencingShiftFromMatches(sourceSpectrumPL, matchingSpectrumPL, thresholdScore=4,  rawDataDict=None):

    df = _createMatchingDF(sourcePeakLists=[sourceSpectrumPL], matchingPeakLists=[matchingSpectrumPL],  rawDataDict=rawDataDict )
    df = df[df[mv.Reference_PeakPid].notna()]

    # filter the top scores
    df = df[df[mv.Reference_PeakMatchScore] >= thresholdScore]
    # getDeltas
    deltas = df[mv.Control_PeakPosition].astype(float) - df[mv.Reference_PeakPosition].astype(float)
    deltas = [d for d in deltas if d]  # remove zero, nones. 0  are most likely unsnapped peaks, rather than a perfect match
    y = np.array(deltas)
    shift = 0
    if len(y)>0:
        try:
            statistics, edges, binNumbers, fittedCurve, mostCommonBinNumber, highestValues, fittedCurveExtremum = _getBins(y)
            shift = np.median(highestValues)
        except Exception as err:
            getLogger().warning(f'Cannot find a shift value for {sourceSpectrumPL}, {matchingSpectrumPL}. Error: {err}')
    return shift

class FilteringDefinitionsABC(object):
    """
    A base class for creating the filtering widgets
    """
    MappingNames = {}
    DefaultConditions = {}
    DefaultSorting = {}
    _SORTING = 'sorting'

    def getConditions(self):
        """Get the values as a dict. Same format as the input"""
        return self.DefaultConditions

    def setConditions(self, conditions):
        """Update the DefaultConditions"""
        self.DefaultConditions.update(conditions)

    def getSorting(self):
        """Get the values as a dict. Same format as the input"""
        return self.DefaultConditions

    def setSorting(self, sortingDict):
        """Update the DefaultSorting"""
        self.DefaultSorting.update(sortingDict)


class MatchesFilteringDefinition(FilteringDefinitionsABC):
    """
    Substance class for creating the filtering system
    """
    MappingNames = {
                    mv.SpectrumHit_PeakScore: mv._BS,
                    mv.Reference_PeakMatchScore: mv._MS,
                    mv.Control_PeakSNR: mv._RelSNR_,
                    mv.SpectrumHit_PeakDisplacementScore: mv._DS,
                    # mv.Reference_Flag_Label: mv.Flag,
                    }

    DefaultConditions = {
                        mv.SpectrumHit_PeakScore: ((">", 0.1), ("<", 1)),
                        mv.SpectrumHit_PeakDisplacementScore: ((" ", " "),),
                        mv.Reference_PeakMatchScore: ((">", 1),),
                        mv.Control_PeakSNR: ((">", 1.5),),
                        # mv.Reference_Flag_Label: (('!=', mv.EXCLUDED),),
                        }

    DefaultSorting = {
                     mv.SpectrumHit_PeakScore: False # Ascending:True/False
                     }


class SubstancesFilteringDefinition(FilteringDefinitionsABC):
    """
    Substance class for creating the filtering system
    """
    MappingNames = {
                    mv.Reference_Score:mv._SuBS_,
                    mv.Reference_MatchScore: mv._SuMS_,
                    mv.Control_Relative_SNR: mv._RelSNR_,
                    mv.Reference_DisplacementScore: mv._SuDS_,
                    # mv.Reference_Flag_Label: mv.Flag,
                    }

    DefaultConditions = {
                        mv.Reference_Score: (('>', 0.01), ('<', 1)),
                        mv.Reference_DisplacementScore: (('',''),),
                        mv.Reference_MatchScore: (('>', 1),),
                        mv.Control_Relative_SNR: (('>', 1.5),),
                        # mv.Reference_Flag_Label: (('!=', mv.EXCLUDED),),
                        }

    DefaultSorting = {
                     mv.Reference_Score: False # Ascending:True/False
                     }


class SamplesFilteringDefinition(FilteringDefinitionsABC):
    """
    Samples class for creating the filtering system
    """
    MappingNames = {
                    mv.SpectrumHit_Score:mv._SaBS_,
                    mv.Spectral_Similarity: mv._SaSS_,
                    mv.SpectrumHit_MatchScore: mv._SaMS_,
                    mv.Control_Relative_SNR: mv._RelSNR_,
                    mv.SpectrumHit_DisplacementScore: mv._SaDS_,
                    }

    DefaultConditions = {
                        mv.SpectrumHit_Score: (('>', 0.01), ('<', 1)),
                        mv.SpectrumHit_DisplacementScore: (('', ''),),
                        mv.SpectrumHit_MatchScore: (('', ''),),
                        mv.Spectral_Similarity: (('', ''),),
                        }

    DefaultSorting = {
                     mv.Spectral_Similarity: True # Ascending:True/False
                     }


# df = _getMockPeakMatches1D()
# df.to_excel('/Users/luca/Desktop/test.xlsx')
