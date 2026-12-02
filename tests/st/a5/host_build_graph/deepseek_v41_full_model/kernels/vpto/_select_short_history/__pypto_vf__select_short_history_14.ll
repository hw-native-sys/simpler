; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare { <128 x i16>, <128 x i16> } @llvm.hivm.vdintlv.v128i16(<128 x i16>, <128 x i16>)

declare <256 x i1> @llvm.hivm.vcmp.ne.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8>, <256 x i8>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vv.all()

declare void @llvm.hivm.mem.bar.vst.vst()

define void @__pypto_vf__select_short_history_14(ptr addrspace(6) %0, i64 %1, i32 %2, i32 %3, i64 %4, i32 %5) #0 {
  %7 = getelementptr i32, ptr addrspace(6) %0, i64 24968
  %8 = getelementptr i32, ptr addrspace(6) %0, i64 8192
  %9 = getelementptr i16, ptr addrspace(6) %0, i64 17152
  %10 = getelementptr i16, ptr addrspace(6) %0, i64 33536
  br label %11

11:                                               ; preds = %aivscope.latch, %6
  %12 = phi i64 [ %106, %aivscope.latch ], [ 0, %6 ]
  %13 = icmp slt i64 %12, 1
  br i1 %13, label %14, label %107

14:                                               ; preds = %11
  %15 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %16 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %17 = sdiv i64 %1, 128
  %18 = mul i64 %17, 128
  %19 = icmp ne i64 %1, %18
  %20 = icmp slt i64 %1, 0
  %21 = icmp ne i1 %20, false
  %22 = and i1 %19, %21
  %23 = add i64 %17, -1
  %24 = select i1 %22, i64 %23, i64 %17
  %25 = trunc i64 %4 to i32
  %26 = call <256 x i1> @llvm.hivm.pset.b8(i32 9)
  %27 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 127, <256 x i1> %15, i32 1)
  %28 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 65535, <256 x i1> %16, i32 1)
  %29 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 7, <256 x i1> %16, i32 1)
  %30 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %15, i32 1)
  %31 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %2, <256 x i1> %16, i32 1)
  %32 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %16, i32 1)
  %33 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %3, <256 x i1> %16, i32 1)
  %34 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %25, <256 x i1> %16, i32 1)
  %35 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %5, <256 x i1> %16, i32 1)
  %36 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 -1, <256 x i1> %15, i32 1)
  %37 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %15, i32 1)
  br label %38

38:                                               ; preds = %43, %14
  %39 = phi i64 [ %104, %43 ], [ 0, %14 ]
  %40 = phi <128 x i16> [ %102, %43 ], [ %30, %14 ]
  %41 = phi <128 x i16> [ %103, %43 ], [ %30, %14 ]
  %42 = icmp slt i64 %39, %24
  br i1 %42, label %43, label %105

43:                                               ; preds = %38
  %44 = mul i64 %39, 128
  %45 = trunc i64 %44 to i32
  %46 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 %45, i32 0)
  %47 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %46, i32 64, <256 x i1> %16)
  %48 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %46, <64 x i32> %31, <256 x i1> %16)
  %49 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %46, i16 3, <256 x i1> %16)
  %50 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %46, <64 x i32> %29, <256 x i1> %16)
  %51 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %7, <64 x i32> %49, <256 x i1> %48)
  %52 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %47, i16 3, <256 x i1> %16)
  %53 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %47, <64 x i32> %29, <256 x i1> %16)
  %54 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %47, <64 x i32> %31, <256 x i1> %16)
  %55 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %7, <64 x i32> %52, <256 x i1> %54)
  %56 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %51, <64 x i32> %32, <256 x i1> %16)
  %57 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %51, i16 3, <256 x i1> %16)
  %58 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %51, <64 x i32> %33, <256 x i1> %16)
  %59 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %56, <256 x i1> %48, <256 x i1> %16)
  %60 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %57, <64 x i32> %50, <256 x i1> %16)
  %61 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %55, i16 3, <256 x i1> %16)
  %62 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %58, <256 x i1> %59, <256 x i1> %16)
  %63 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %61, <64 x i32> %53, <256 x i1> %16)
  %64 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %60, i16 7, <256 x i1> %16)
  %65 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %55, <64 x i32> %32, <256 x i1> %16)
  %66 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %65, <256 x i1> %54, <256 x i1> %16)
  %67 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %60, <64 x i32> %34, <256 x i1> %16)
  %68 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %63, i16 7, <256 x i1> %16)
  %69 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %67, <256 x i1> %62, <256 x i1> %16)
  %70 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %55, <64 x i32> %33, <256 x i1> %16)
  %71 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %70, <256 x i1> %66, <256 x i1> %16)
  %72 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %8, <64 x i32> %64, <256 x i1> %69)
  %73 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %63, <64 x i32> %34, <256 x i1> %16)
  %74 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %73, <256 x i1> %71, <256 x i1> %16)
  %75 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %72, <64 x i32> %32, <256 x i1> %16)
  %76 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %75, <256 x i1> %69, <256 x i1> %16)
  %77 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %8, <64 x i32> %68, <256 x i1> %74)
  %78 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %72, <64 x i32> %35, <256 x i1> %16)
  %79 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %78, <256 x i1> %76, <256 x i1> %16)
  %80 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %60, <64 x i32> %28, <256 x i1> %79)
  %81 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %77, <64 x i32> %32, <256 x i1> %16)
  %82 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %81, <256 x i1> %74, <256 x i1> %16)
  %83 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %77, <64 x i32> %35, <256 x i1> %16)
  %84 = bitcast <64 x i32> %80 to <128 x i16>
  %85 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %83, <256 x i1> %82, <256 x i1> %16)
  %86 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %63, <64 x i32> %28, <256 x i1> %85)
  %87 = bitcast <64 x i32> %86 to <128 x i16>
  %88 = call { <128 x i16>, <128 x i16> } @llvm.hivm.vdintlv.v128i16(<128 x i16> %84, <128 x i16> %87)
  %89 = extractvalue { <128 x i16>, <128 x i16> } %88, 0
  %90 = extractvalue { <128 x i16>, <128 x i16> } %88, 1
  %91 = call <256 x i1> @llvm.hivm.vcmp.ne.u.z.v128i16(<128 x i16> %89, <128 x i16> %36, <256 x i1> %15)
  %92 = bitcast <128 x i16> %89 to <64 x i32>
  %93 = call <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6) %0, <64 x i32> %92, <256 x i1> %91)
  %94 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %93, <128 x i16> %37, <256 x i1> %91)
  %95 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %94, <128 x i16> %27, <256 x i1> %91)
  %96 = bitcast <128 x i16> %95 to <256 x i8>
  %97 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8> %96, <256 x i8> %96)
  %98 = extractvalue { <256 x i8>, <256 x i8> } %97, 0
  %99 = extractvalue { <256 x i8>, <256 x i8> } %97, 1
  %100 = mul i64 %44, 2
  %101 = getelementptr i8, ptr addrspace(6) %9, i64 %100
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %95, ptr addrspace(6) %101, i32 0, i32 1, i32 0, <256 x i1> %15)
  %102 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %40, <256 x i8> %99, <256 x i1> %26, i32 0)
  %103 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %41, <256 x i8> %99, <256 x i1> %26, i32 1)
  call void @llvm.hivm.mem.bar.vv.all()
  %104 = add i64 %39, 1
  br label %38

105:                                              ; preds = %38
  call void @llvm.hivm.mem.bar.vst.vst()
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %40, ptr addrspace(6) %10, i32 0, i32 1, i32 0, <256 x i1> %15)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %41, ptr addrspace(6) %10, i32 256, i32 1, i32 0, <256 x i1> %15)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %105
  %106 = add i64 %12, 1
  br label %11, !llvm.loop !1

107:                                              ; preds = %11
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
